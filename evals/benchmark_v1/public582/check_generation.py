"""Offline check from the seeded wardrobe through the Stylist provider payload."""
from build import root, read, write, out, pilot, vision
from evals.benchmark_v1.pilot.api_runtime import ApiPilotExecutor, database_session
from styleforge.repositories.wardrobe_repository import list_items
from styleforge.agentic.environment import Environment, _wardrobe_summary
from styleforge.agentic.batch_recommendation import BatchRecommendationRunner
from styleforge.agentic.context.assembler import ContextAssembler
from styleforge.agentic.context.prompt_assembler import PromptAssembler
from styleforge.agentic.context.guard import ContextGuard
from styleforge.core.categories import infer_slot
from styleforge.models.agentic_contract import EnvironmentFacts
from styleforge.services.item_evidence import item_fact_text
from styleforge.services.catalog_vector_store import CatalogVectorStore

def check():
    case = next(c for c in read(out/'manifest.json')['cases'] if c['case_id']=='FORMAL-R009')
    settings = pilot.Settings.from_env()
    executor = ApiPilotExecutor(base_dsn=settings.database_dsn,artifacts=read(out/'artifacts.json'),
                                visual_attributes=pilot.load_visual_attribute_cache(vision))
    try:
        executor.start(case)
        with database_session(executor.dsn) as db:
            items = list_items(db,executor.user_id)
            retriever = executor.workflow.wardrobe_retriever
            ids = {i.item_id for i in items}
            original = CatalogVectorStore(settings.embedding_dir)
            print('Original ID matches:',len(ids.intersection(original.item_ids)),flush=True)
            assert len(ids)==executor.image_vectors_seeded==582
            query = case['conversation']['initial_user_message']
            facts = EnvironmentFacts(wardrobe_summary=_wardrobe_summary(items,query))
            env = Environment(db,items,facts,wardrobe_retriever=retriever)
            dresses = retriever.search('black dress',items,connection=db,limit=12)
            assert dresses.mode=='hybrid' and dresses.diagnostics['semantic_scored']==69
            hits = retriever.search('casual family dinner',items,connection=db,limit=12)
            print(hits.mode,hits.diagnostics,flush=True)
            assert hits.diagnostics['semantic_scored']==582 and set(hits.item_ids)<=ids
            initial = env.prefetch_request_candidates(query,semantic_query='comfortable casual family dinner',
                                                       required_slots=['top','bottom','footwear'])
            state = dict(request=query,environment_facts=facts.model_copy(update={'request_candidates':initial}),
                         semantic_required_slots=['top','bottom','footwear'],task_type='outfit_recommend')
            runner = BatchRecommendationRunner(None,env)
            expanded = runner._expanded_candidate_facts(state)
            state['environment_facts'] = expanded
            context = ContextAssembler().assemble('stylist_batch',state)
            assembler = PromptAssembler(instructions_root=root/'apps/api/styleforge/agentic/instructions')
            message = ContextGuard().check(assembler.build('stylist_batch',context,[])).bundle.model_user_message
            cards = expanded.request_candidates
            assert len(cards)==32 and all(i.item_id in ids for i in cards)
            missing = [i.item_id for i in cards if item_fact_text(i,description_limit=160) not in message]
            report = dict(verified_vectors=executor.image_vectors_seeded,mode=hits.mode,
                          retrieval=env.wardrobe_search_diagnostics,initial=len(initial),visible=len(cards),
                          visual=sum(bool(i.visual_description and not i.color_conflict) for i in cards),
                          missing=missing,chars=len(message),prompt=message)
            assert len(env.wardrobe_search_diagnostics)==8
            assert all(r['semantic_available'] for r in env.wardrobe_search_diagnostics)
            first = {i.item_id for i in cards}
            keep = [next(i.item_id for i in cards if infer_slot(i.item_type)==slot)
                    for slot in ('top','bottom','footwear')]
            baseline = dict(item_ids=keep,outfit=env.snapshot_outfit('before',keep),
                            review=dict(approved=False,revision_directive=dict(
                                preserve_slots=['top','bottom'],replace_slots=['footwear'],
                                replacement_goals=['white casual sneakers'])))
            retrieval = runner._retrieve_revision_alternatives(state,[baseline])
            state['batch_revision_retrieval'] = retrieval
            revised = runner._expanded_candidate_facts(state,[baseline])
            state['environment_facts'] = revised
            context = ContextAssembler().assemble('stylist_batch',state)
            second = ContextGuard().check(assembler.build('stylist_batch',context,[])).bundle.model_user_message
            replacements = set(retrieval['targets'][0]['replacements'][0]['candidate_item_ids'])
            shown = {i.item_id for i in revised.request_candidates if item_fact_text(i,description_limit=160) in second}
            assert replacements and replacements | set(keep) <= shown
            assert len(shown)==len(revised.request_candidates) and shown<=ids
            report.update(revised_count=len(shown),replacements=len(replacements),
                          new_replacements=len(replacements-first),revision_prompt=second)
            write('generation_probe.json',report)
            print({k:v for k,v in report.items() if k not in ('prompt','retrieval','revision_prompt')})
            assert not missing and report['visual']>0
    finally:
        executor.close()

if __name__=='__main__':
    check()
