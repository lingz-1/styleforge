# 数据与索引

## 统计范围

| 指标 | 读取方式 |
|---|---|
| 全部商品 | PostgreSQL `catalog_items` 的唯一商品 ID，含个人商品 |
| 用户活跃衣柜 | 按用户筛选 `wardrobe_items.active = 1` |
| 公共图像向量 | 配置的嵌入目录中的 `embeddings.npy` 和 `item_ids.json` |
| 公共索引 | 索引目录中的 `fashionclip.index` 和 `item_ids.json` |
| 个人向量 | `personal_item_embeddings`，按商品 ID 与目录关联 |

用户衣柜是商品的授权子集。个人商品可以拥有独立向量，公共索引行数无需等于全库或单个衣柜的数量。评测场景中的衣柜来自固定输入，不能充当部署统计。

## 只读核对

在仓库根目录设置应用数据库连接并准备好 FashionCLIP 产物。执行以下命令需安装 NumPy、FAISS 和数据库依赖。

```powershell
$env:PYTHONPATH = "$PWD\apps\api"
D:\anaconda\envs\style\python.exe scripts\check_catalog_snapshot.py
```

[检查脚本](../scripts/check_catalog_snapshot.py)以只读事务查询目录与演示衣柜。它核对两份 ID 顺序、唯一性、目录归属、向量矩阵形状、FAISS 维度和两个 manifest，汇总未进入公共索引的商品状态。该检查不比较向量逐元素内容，也不自动补建缺失的向量。

## 构建与存放

原始数据目录保持只读。导入前核对数据许可与实际路径。按数据源使用 [Garments2Look 导入](../apps/api/styleforge/pipelines/import_garments2look.py) 或 [Mytheresa 导入](../apps/api/styleforge/pipelines/import_mytheresa.py)。个人衣物可通过[订单预览](ORDER_WARDROBE_IMPORT.md)或[上传接口](WARDROBE_MOBILE_API.md)加入。

FashionCLIP 用于图像与文本表示。[嵌入管线](../apps/api/styleforge/pipelines/build_embeddings.py)生成矩阵和 ID 映射，[FAISS 管线](../apps/api/styleforge/pipelines/build_faiss_index.py)构建检索索引。模型、索引、缓存和检查报告放在工作区 `artifacts/` 内。切换数据集或模型后需重新核对 ID 和维度。
