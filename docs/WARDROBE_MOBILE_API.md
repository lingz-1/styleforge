# 小程序衣柜管理接口文档

> 项目版本：v1.0.0（微信小程序前端 + StyleForge FastAPI 后端）
> 源码核对日期为 2026-12-17，依据 [API 路由](../apps/api/styleforge/api.py) 与[个人衣物服务](../apps/api/styleforge/services/wardrobe_item_service.py)。
> 范围：衣柜管理（分类展示 / 拍照上传创建 / 修改 / 删除 / 订单导入 / 实拍图）

## 1. 总览

### 1.1 Base URL

| 阶段 | Base URL | 说明 |
|---|---|---|
| 本地开发 | `http://127.0.0.1:8000` | 微信开发者工具需勾选「不校验合法域名」 |
| 真机预览 | 受保护的 HTTPS 测试入口 | 默认回环模式不接受局域网直接访问。应先配置认证和受控转发 |
| 正式发布 | `https://<备案域名>` | 需 HTTPS + ICP 备案（后续） |

### 1.2 通用约定

- 请求/响应均 `application/json`（图片以 base64 字符串传输）。
- 业务错误通常返回 `detail` 与 `error`。`error` 包含 `code`、`message`、`request_id`、`retryable`。认证中间件可仅返回 `detail`，字段校验错误的 `detail` 可以是数组。
- 小程序在“我的”中输入对应用户 ID 和原始令牌后点“应用”。令牌仅保存在应用内存，重启后需要重新配置。真机请在 `app.js` 配置已核准的 HTTPS 源地址，无尾部斜杠。
- 本机兼容模式允许切换演示用户。固定用户或 Bearer 模式要求路径中的用户 ID 与认证主体一致。图片请求也要带凭据，切勿把令牌拼进图片 URL。详见[安全部署](SECURITY_DEPLOYMENT.md)。

### 1.3 数据来源说明

衣柜商品有三种常见来源。个人来源标识使用用户 ID 的 SHA-256 摘要前 16 位，不能据此区分订单与拍照。

| 来源 | 场景 | source 字段 |
|---|---|---|
| 订单导入 | 从购物订单导入，缺图时可补图 | `personal-*` |
| 手动拍照 | 用户拍照上传并填写基本信息 | `personal-*` |
| 目录添加 | 从数据集目录挑选（可选能力） | `polyvore` / `mytheresa` |

## 2. 核心数据结构

### 2.1 Item（衣柜商品）

`GET /wardrobes/{user_id}` 返回的 `items[]` 元素字段：

| 字段 | 类型 | 说明 |
|---|---|---|
| item_id | string | 商品唯一 ID |
| source | string | 数据来源（`personal-*`/`polyvore`/`mytheresa`） |
| gender | string | 目标人群（women/men/girls/boys/baby/life） |
| item_type | string | 品类（top/pants/shoes/dress/outwear/…），**前端分组依据** |
| main_category | string | 主类目 |
| name | string | 商品名称 |
| color | string | 颜色 |
| description | string | 描述 |
| image_status | string | `available`/`missing`/`unbound` |
| embedding_status | string | `pending`/`ready`/`failed`（嵌入是否就绪） |
| image_url | string | 商品图相对路径（拼接 Base URL 使用） |
| attributes | object | 衣物属性。衣柜列表不返回订单号哈希或购买时间 |
| features / feature_sources | array / object | 可用特征列表，以及按特征记录的证据来源列表 |

## 3. 接口列表

### 3.1 获取衣柜（按衣物类型分类展示）

**已存在** · `GET /wardrobes/{user_id}`

返回当前用户衣柜全部 `active=1` 商品。

请求参数：

| 参数 | 类型 | 必填 | 说明 |
|---|---|---|---|
| user_id | path | 是 | 用户 ID |

响应 `200`：

```json
{
  "user_id": "demo-user",
  "count": 1,
  "items": [
    {
      "item_id": "139692178_2",
      "source": "polyvore",
      "gender": "women",
      "item_type": "top",
      "main_category": "top",
      "name": "Silk Blouse",
      "color": "White",
      "description": "",
      "image_status": "available",
      "embedding_status": "ready",
      "image_url": "/items/139692178_2/image"
    }
  ]
}
```

**前端分组**：按 `item_type` 前端分组渲染（上装/下装/鞋/连衣裙/外套/配饰…）。分组标签映射见 `docs` 或前端常量表。

### 3.2 拍照上传创建衣物（无订单信息）

`POST /wardrobes/{user_id}/items/photo`

用户拍照或选图后提交图片和品类，服务端保存个人衣物、加入衣柜并尝试生成嵌入。

请求体：

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| filename | string | 是 | 文件名（如 `photo.jpg`），限 255 |
| content_base64 | string | 是 | 图片 base64，≤20MB（上限约 30M 字符） |
| name | string | 否 | 最长 128 字符，空名称使用“未命名衣物” |
| item_type | string | 是 | 非空，最长 64 字符，必须为服务端支持的品类 |
| subtype | string | 否 | 子类（如 shirt/jeans） |
| color | string | 否 | 颜色 |
| gender | string | 否 | 目标人群（默认 women） |
| size | string | 否 | 尺码 |

可先调用 `POST /wardrobes/{user_id}/items/analyze` 预填，再由用户确认品类。创建和修改都可传入可选的 `attributes` 对象。

响应 `201`：

```json
{
  "item_id": "personal:7f3a...",
  "item": {
    "item_id": "personal:7f3a...",
    "source": "personal-7f3a...",
    "gender": "women",
    "item_type": "top",
    "name": "我的白色衬衫",
    "color": "white",
    "image_status": "available",
    "embedding_status": "ready",
    "image_url": "/items/personal:7f3a.../image"
  },
  "embedding": {
    "status": "completed",
    "embedded_items": 1,
    "image_embeddings": 1,
    "text_embeddings": 0
  }
}
```

错误：

| 状态码 | 场景 |
|---|---|
| 413 | 图片超过 20MB |
| 422 | base64 非法 / item_type 非法 / 缺必要字段 |

衣物保存后如果嵌入生成异常，接口仍可返回 201。检查 `embedding.status` 和 `embedding.retryable`，需要补嵌时调用 `POST /wardrobes/{user_id}/embeddings/retry`，避免重复创建衣物。

### 3.3 修改衣物信息

`PUT /wardrobes/{user_id}/items/{item_id}`

修改个人衣物时仅更新提供的字段。保存后旧向量失效，服务会尝试重新生成向量。

请求体（全部可选，至少一个）：

```json
{
  "name": "白色真丝衬衫",
  "item_type": "top",
  "subtype": "shirt",
  "color": "white",
  "gender": "women",
  "size": "M"
}
```

响应 200 包含 `item_id`、`item` 和 `embedding`。元数据保存成功后，嵌入仍可能返回 `failed`，可单独重试。

错误：

| 状态码 | 场景 |
|---|---|
| 404 | 商品不存在或不在该用户衣柜 |
| 422 | 非法 item_type / 空请求体 |

### 3.4 删除衣物

**已存在** · `DELETE /wardrobes/{user_id}/items/{item_id}`

软删除（`active=0`），不物理删除数据。

响应 `200`：

```json
{ "user_id": "demo-user", "item_id": "139692178_2", "active": false }
```

错误：`404`（商品不在衣柜）。

### 3.5 订单导入（预览 / 提交）

**已存在**，小程序复用 PC 端流程：

| 接口 | 说明 |
|---|---|
| `POST /wardrobes/{user_id}/imports` | 上传订单 Excel（`filename` + `content_base64` + `default_audience`），返回脱敏预览 `{batch, count, rows[]}` |
| `GET /wardrobes/{user_id}/imports/{batch_id}` | 获取某批次预览 |
| `POST /wardrobes/{user_id}/imports/{batch_id}/commit` | 提交选中行加入衣柜（`selections[]` + `auto_embed`），自动生成文字嵌入 |

响应 `rows[]` 关键字段（前端预览用）：

| 字段 | 说明 |
|---|---|
| row_id | 行 ID（提交时用） |
| order_status | 订单状态 |
| order_eligibility | `eligible`/`ineligible`/`unknown`（收货门槛） |
| product_name | 商品名 |
| predicted_item_type / subtype / color | 自动识别结果 |
| confidence | 置信度 |
| decision | `candidate`/`excluded`/`committed`/`rejected` |
| catalog_item_id | 已提交后的商品 ID（提交后回显） |

### 3.6 给已有衣物上传实拍图

**已存在** · `POST /wardrobes/{user_id}/items/{item_id}/image`

补图成功后服务会尝试重新生成嵌入。图片已保存但向量生成失败时，返回 200 和 `embedding.status=failed`，可按 `retryable` 选择补嵌。

请求体：`{filename, content_base64}`（≤20MB）。

响应 `200`：

```json
{
  "item_id": "personal:...",
  "image_status": "available",
  "embedding": { "status": "completed", "embedded_items": 1, "image_embeddings": 1 }
}
```

### 3.7 商品详情与图片

**已存在**：

| 接口 | 说明 |
|---|---|
| `GET /items/{item_id}` | 商品详情（同 Item 结构） |
| `GET /items/{item_id}/image` | 主图（返回图片字节流） |
| `GET /items/{item_id}/images` | 多图列表（Mytheresa 等一衣多图） |
| `GET /items/{item_id}/images/{position}` | 按位置读取图片字节流 |

## 4. 错误码约定

| 状态码 | 含义 | 前端处理建议 |
|---|---|---|
| 400 | 请求不符合接口约束 | 核对输入 |
| 401 | 缺少有效的 Bearer 令牌 | 重新获取凭据 |
| 403 | 来源或用户身份不符合访问策略 | 核对访问入口和当前用户 |
| 404 | 资源不存在 | 提示并刷新列表 |
| 409 | 状态冲突（如图片不可用） | 提示具体原因 |
| 413 | 上传过大 | 提示压缩图片 |
| 422 | 校验失败 | 展示 detail 提示 |
| 500 | 服务端错误 | 提示稍后重试 |

## 5. 前端实现建议

- **衣柜页**：`GET /wardrobes/{user_id}` → 按 `item_type` 分组（`Map<item_type, Item[]>`）渲染九宫格；无图商品显示占位"暂无实拍图"。
- **拍照上传** 使用 `wx.chooseMedia` 选择图片，压缩并编码为 base64，再提交到 `POST /wardrobes/{user_id}/items/photo`。补图使用 `POST /wardrobes/{user_id}/items/{item_id}/image`。
- **修改与删除** 对 `/wardrobes/{user_id}/items/{item_id}` 分别使用 `PUT` 和 `DELETE`。
- **订单导入** 将工作簿提交到 `POST /wardrobes/{user_id}/imports`，用户选择预览行后调用 `POST /wardrobes/{user_id}/imports/{batch_id}/commit`。
- **图片加载**：`image_url` 拼接 Base URL；`image_status != available` 时显示占位。
- **批量识别** 使用 `POST /wardrobes/{user_id}/items/batch-recognize`，每次 1–30 张，返回 202。通过 `GET /wardrobes/{user_id}/recognition-batches/{batch_id}` 查询进度。
