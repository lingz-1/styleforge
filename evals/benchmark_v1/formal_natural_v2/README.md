# Benchmark v1 Natural Dialogue v2

该目录用于重构用户可见语言，不覆盖现有`formal/`正式数据。

当前阶段包含36条自然语言候选及其可执行状态夹具：

- 六类任务各6条；
- 单轮11条、多轮14条、业务恢复7条、边界4条；
- 用户可见文本与隐藏测试合同分离；
- 已绑定冻结衣橱fixture、真实衣物key、会话历史、当前搭配、活动任务状态、修改台账和恢复检查点；
- 尚未冻结最终Oracle哈希或锁定测试Split，因此不能冒充240条正式成绩；
- 人工确认语气后才允许扩展到240条。

文件：

- `preview_source.json`：初始提问、自然后续轮次及隐藏合同；
- `audit_preview.py`：自然度禁用词、分布和交互结构审计；
- `preview_audit.json`：审计结果。
- `execution_states.json`：运行器实际注入PostgreSQL会话的状态；
- `execution_state_audit.json`：状态完整性审计。
- `natural_pilot_manifest.json`：36条可直接交给Pilot运行器的完整Case；
- `natural_pilot_artifacts.json`：衣橱快照、外部证据、状态fixture和执行状态；
- `natural_pilot_audit.json`：完整Pilot构建审计。

执行语义：

- 首轮开始前已有的历史，只对“这套/刚才/继续修改”等依赖前文的用例预置；
- 同一测试运行中产生的用户输入、模型输出和修改结果由运行器逐轮写入，不重复伪造为初始历史；
- 多轮脚本使用原始自然语言，不再统一改写成“补充一下：……”；
- `ApiPilotExecutor`在基线快照前写入预置历史和状态，基线后产生的变化才计入测评。
