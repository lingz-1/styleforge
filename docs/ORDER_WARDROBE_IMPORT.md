# 订单衣柜导入与增量嵌入

## 严格准入规则

订单导入采用白名单策略，只有以下订单状态可以进入候选：

- `交易成功`
- `已完成`
- `订单完成`
- `已收货`
- `确认收货`
- `已签收`

以下情况一律排除：

- `买家已付款`、`卖家已发货`、`待收货`等尚未确认收货的状态；
- `交易关闭`、`订单关闭`、`已取消`等无效订单；
- 退款中、退款成功、申请退款、退货中、售后中、维权中等异常信号；
- 缺失订单状态或无法识别的状态；
- 充值、生活用品及无法识别为服饰的商品。

如导出文件包含`退款状态`、`售后状态`、`退货状态`、`物流状态`或`收货状态`等列，解析器会一并检查。即使订单主状态显示成功，只要存在退款、退货或售后异常信号，也不能导入。

淘宝导出表的多商品订单通常只在第一件商品所在行填写订单号和订单状态，其余商品行留空。解析器会向下继承所属订单的订单号、状态、时间和店铺，但不会继承商品金额或实付金额。

提交接口会再次检查`order_eligibility = eligible`，因此手工修改商品品类或直接调用 API 都不能绕过订单状态限制。

## 字段与隐私

支持的字段别名包括：

- 订单：订单号、订单提交时间、订单状态、店铺名称；
- 售后：退款状态、售后状态、退货状态、物流状态、收货状态；
- 商品：商品名称、商品链接、型号款式、商品数量、商品金额、实付金额。

淘宝商品链接会删除渠道跟踪参数，只保留平台、商品 ID 和规范链接。相同文件通过`(user_id, platform, file_sha256)`去重；未提交批次在解析规则升级后会原地刷新预览。

## 数据流

```text
Excel 上传
  -> 白名单读取、订单子行状态继承、文件 SHA-256 去重
  -> 收货/退款/退货/售后硬过滤
  -> 服饰品类与属性预测
  -> 用户预览、选择和修正属性
  -> 提交层再次校验订单准入状态
  -> 写入个人衣柜
  -> 有图生成图像嵌入；无图生成文字嵌入
  -> 推荐时与目录向量合并评分
```

## 数据库

Schema v5 包含：

- `wardrobe_import_batches`：文件级审计、去重和提交状态；
- `wardrobe_import_rows`：脱敏后的订单状态、准入结论、逐行预测和用户决策；
- `personal_wardrobe_items`：已确认衣物、订单来源哈希、购买信息和拥有状态；
- `personal_item_embeddings`：个人单品的增量 FashionCLIP 向量。

只有同时满足以下条件的记录参与推荐：

```text
ownership_status = owned
review_status = confirmed
wardrobe_items.active = 1
```

## 安装 Excel 读取依赖

```powershell
D:\anaconda\envs\style\python.exe -m pip install "openpyxl>=3.1,<4" `
  -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 当前操作入口

Web 在 `/import` 上传 Excel，点“生成导入预览”，人工检查状态并勾选后再点“确认并加入衣柜”。也可使用下文 CLI 或批次 API。只提交仍然拥有的衣物，保留历史预览用于核对解析器版本。

## 命令行预览

使用独立 PostgreSQL 验收库。预览会保存批次，默认不提交衣物，不生成嵌入。以下示例从环境变量读取指定的订单文件路径和数据库连接。

```powershell
if (!$env:STYLEFORGE_DATABASE_DSN -or !$env:ORDER_FILE) { throw 'Set the preview DSN and ORDER_FILE' }
$env:PYTHONPATH = "$PWD\apps\api"
D:\anaconda\envs\style\python.exe -m styleforge.pipelines.import_wardrobe_orders `
  --excel "$env:ORDER_FILE" --user-id personal-user --default-audience women `
  --report "artifacts/imports/preview-$(Get-Date -Format yyyyMMdd-HHmmss).json"
```

优先在 Web 逐件确认仍然拥有的衣物。`--commit-candidates` 会确认所有符合准入条件的候选。文件未提供的售后事实无法从订单状态还原。

## API

- `POST /wardrobes/{user_id}/imports`：上传 Base64 编码的`.xlsx`并创建预览；
- `GET /wardrobes/{user_id}/imports/{batch_id}`：读取批次和脱敏行；
- `POST /wardrobes/{user_id}/imports/{batch_id}/commit`：提交明确选择且通过准入校验的行；
- `POST /wardrobes/{user_id}/items/{item_id}/image`：上传实拍图并重新嵌入。

API 面向本地部署。订单文件和图片默认分别限制为 20 MB；图片会验证并转换为最长边不超过 2400 像素的 JPEG。
