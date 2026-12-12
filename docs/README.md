# StyleForge 文档索引

当前入口：[项目状态](PROJECT_STATUS.md)。其中严格区分已验证、已实现未验证和未完成能力，并记录完整订单表及 Mytheresa 全量路径审计结果。

这组文档面向三类读者：项目维护者、技术面试官和希望在本地复现演示的人。

| 文档 | 内容 |
|---|---|
| [项目状态](PROJECT_STATUS.md) | 当前完成度、验证证据、未验证改动与已知限制 |
| [问题与解决记录](ISSUE_LOG.md) | 按日期记录每次排查与修复（现象、根因、修复、验证） |
| [开发过程记录](DEVELOPMENT_LOG.md) | 按批次记录需求边界、设计、实现顺序、开发故障与验证证据 |
| [系统架构](ARCHITECTURE.md) | 多 Agent 边界、数据流、约束与降级路径 |
| [多 Agent 重构记录（2026-10-04）](AGENT_REFACTOR_2026-10-04.md) | 统一语义、共享审校、新旧同批比较、回归证据及尚未完成的结构迁移 |
| [多 Agent 重构与 fit_goal 检索验证（2026-10-13）](AGENT_REFACTOR_2026-10-13.md) | 关键适配目标检索、单品有界修订、119 项回归及当前 B2/B3 真实 API 对照 |
| [MCP 集成](MCP_INTEGRATION.md) | 官方 Time/Fetch 公共 MCP、StyleForge MCP Server、六任务调用流程、安全边界与验证方法 |
| [Prompt 注入防护](PROMPT_SECURITY.md) | 动态上下文信任边界、工具授权、出站拦截、测试与剩余风险 |
| [扩展任务业务与 API](EXTENDED_TASKS.md) | Context Pack、五类扩展业务、统一执行接口、输入输出与边界 |
| [会话与记忆契约](SESSION_CHAT_MEMORY.md) | 多轮对话持久化 + Context-Aware 偏好记忆闭环的接口与 Schema 契约 |
| [小程序衣柜接口](WARDROBE_MOBILE_API.md) | 微信小程序衣柜管理 API 契约（上传/编辑/订单导入/实拍图） |
| [天气上下文工具](WEATHER_CONTEXT.md) | Agent 1 上下文需求、Open-Meteo 事实、Context Router、失败语义与配置 |
| [天气与时空上下文 V2 方案](WEATHER_CONTEXT_V2_PLAN.md) | 隐含天气识别、设备定位、时间/事件解析、小时预报、三 Agent 契约、场景矩阵与开发分期（设计完成，尚未实现） |
| [数据与模型](DATA_AND_MODELS.md) | 数据审计、严格搭配子集、FashionCLIP 与 FAISS 产物 |
| [中英分类结构](category_taxonomy.md) | 27 大类 + 70 细分类中英标签、上传表单大类必选/细分类可选联动 |
| [本地部署](LOCAL_DEPLOYMENT.md) | 环境、初始化、API、Streamlit 和故障排查 |
| [测试与评估](TESTING_AND_EVALUATION.md) | 评估方案总纲：单元/集成测试与离线质量指标 |
| [评估计划 v2](EVALUATION_PLAN_V2.md) | 当前六任务 Harness 的分层评估、公开 Benchmark、基线、消融与实施阶段 |
| [搭配质量与系统效率测评计划](OUTFIT_QUALITY_EVALUATION_PLAN.md) | 以搭配质量为主、效率为辅的真实 API 测评协议、公开 Benchmark 对照、人工盲评、统计方法与简历量化口径 |
| [公共衣柜候选竞争验证](../artifacts/evaluation/public/PUBLIC_WARDROBE_QUALITY_SLATE_2026-10-03.md) | 六候选竞争、六类真实 API 结果、逐套质量、Critic 分歧及逐 Agent 耗时；开发验证，不是正式全量 benchmark |
| [批审证据与修订验证](../artifacts/evaluation/public/PUBLIC_WARDROBE_REVIEW_EVIDENCE_WIRE_2026-10-03.md) | 修复规划要求泄漏、紧凑批审和有效修订；完整保留单品质量下降及兼容/缺口未过门槛的真实结果 |
| [候选覆盖与单品有界修订](../artifacts/evaluation/public/PUBLIC_WARDROBE_COVERAGE_REVISION_2026-10-03.md) | 442 项相关回归、10 条跨场景真实 API；逐套质量、两个失败、语义约束与冻结评测差异及成本漏记 |
| [真实 API Pilot 评测报告 V3](EVALUATION_PILOT_REPORT_V3.md) | 六类任务真实 DeepSeek Pilot 的质量、耗时、调用、Token、协议恢复与已知问题 |
| [Polyvore 官方离线基线](POLYVORE_BASELINES.md) | Compatibility/FITB 只读 adapter、三基线、真实运行结果、数据异常与复现命令 |
| [功能测试用例手册](FUNCTIONAL_TEST_CASES.md) | 60 个黑盒功能用例（输入/动作/测试范围/判定方法） |
| [功能覆盖评估报告](EVALUATION_REPORT.md) | 60 用例↔门禁↔实测对照、独立裁判质量级证据、盲区与缺陷记录 |
| [p-outfit 门禁覆盖设计稿](P_OUTFIT_EVAL_TEST_COVERAGE.md) | p-outfit 独立 LLM 评估的门禁测试覆盖表（A-F 组设计） |
| [p-outfit 门禁完成报告](P_OUTFIT_EVAL_TEST_REPORT.md) | p-outfit 门禁设计与实际完成对照、真实运行闭环 |
| [后续工作](NEXT_STEPS.md) | 下一验收顺序、MVP 缺口和作品集完善路线 |
| [复现边界](REPRODUCIBILITY.md) | 当前机器复用路径、干净环境缺口和发布清单 |
| [订单衣柜导入](ORDER_WARDROBE_IMPORT.md) | 收货/退款硬过滤、购物订单预览、确认、数据库结构和自动嵌入 |
| [Mytheresa 接入](MYTHERESA_INTEGRATION.md) | 多受众目录、全量路径审计、安全导入和合并嵌入步骤 |

## 阅读建议

- 想快速了解项目：先读“项目状态”和“系统架构”。
- 想运行演示：直接读“本地部署”。
- 想判断技术可信度：重点看”功能覆盖评估报告”（覆盖矩阵 + 独立裁判质量级证据 + 缺陷记录）、”数据与模型”和”测试与评估”。
- 继续开发：先读“开发过程记录”了解最近的架构决定和踩坑，再按“后续工作”的 P0 清单执行；测试通过前不要提交真实订单或导入主库。
