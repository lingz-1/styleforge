# StyleForge Benchmark v1.0 自然语言测例审阅表

说明：静态中途测例的历史已预置到会话；动态连续问答的后续输入由受约束的 User Simulator 按事件发送。

## 搭配推荐

### FORMAL-R001 · single_turn · single_turn

当前输入：12月9日上午我在上海中心大厦做客户提案，怎么穿？ 会后还得站着聊挺久，鞋舒服点。

### FORMAL-R002 · static_mid_session · multi_turn

历史：

- 用户：12月10日下午要去西岸美术馆，看当代艺术展的话衣服怎么搭？
- 助手：你更在意好看还是舒服？

当前输入：整体轻松一点。

### FORMAL-R003 · business_resume · business_resume

当前输入：要去陆家嘴中心上班，衣服怎么搭？ 我还得走十五分钟去坐地铁。

恢复输入：刚才断了，接着推荐吧。

### FORMAL-R004 · dynamic_continuous · edge_case

当前输入：12月12日上午要在故宫博物院逛故宫和景山，穿什么好？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：整套里不要出现鞋，不过要从头到脚都完整。

### FORMAL-R005 · single_turn · single_turn

当前输入：12月13日下午在深圳湾科技生态园参加公司开放日，怎么穿？ 那天要接待人，也会一直走来走去。

### FORMAL-R006 · dynamic_continuous · multi_turn

当前输入：去白天鹅宾馆参加朋友的婚礼午宴穿什么比较合适？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：仪式结束还要去外面拍照。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：得体就好，不要太隆重。

### FORMAL-R007 · business_resume · business_resume

当前输入：12月15日上午在浙江大学紫金港校区参加毕业答辩，帮我配一下。 要上台展示，后面还得坐很久。

恢复输入：继续刚才那个就行。

### FORMAL-R008 · static_mid_session · edge_case

历史：

- 用户：12月16日下午去成都非遗博览园参加白天音乐节，穿什么比较合适？
- 助手：你更在意好看还是舒服？

当前输入：鞋先别给我配，但最后还是按完整造型出。

### FORMAL-R009 · single_turn · single_turn

当前输入：我准备在南京参加家庭聚餐，给我搭几套。 还得帮忙照顾小孩，衣服别太束手束脚。

### FORMAL-R010 · static_mid_session · multi_turn

历史：

- 用户：12月18日上午要去北京国贸中心，出差开会的话衣服怎么搭？
- 助手：还有别的安排吗？

当前输入：一天里要坐车、开会，晚上还要吃饭。

### FORMAL-R011 · business_resume · business_resume

当前输入：12月19日下午我会在杭州约会散步，给我搭几套。 先在外面走走，之后会进室内。

恢复输入：接着往下说。

### FORMAL-R012 · dynamic_continuous · edge_case

当前输入：去华侨城创意文化园参加设计岗面试，怎么穿？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：可以不配鞋吗？但还是要一套完整穿搭。

### FORMAL-R013 · single_turn · single_turn

当前输入：12月21日上午在徐汇滨江健身后见朋友，怎么穿？ 我不方便再带一整套衣服。

### FORMAL-R014 · dynamic_continuous · multi_turn

当前输入：12月22日下午我要去安福路逛周末市集，帮我搭一下。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：会走很久，还想现场试几件衣服。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：轻松一点，有点层次就行。

### FORMAL-R015 · business_resume · business_resume

当前输入：要去北外滩参加部门年末聚会，衣服怎么搭？ 白天还要正常上班。

恢复输入：刚才断了，接着推荐吧。

### FORMAL-R016 · static_mid_session · edge_case

历史：

- 用户：2027年1月5日上午去上海博物馆东馆做志愿讲解，穿什么比较合适？
- 助手：还有别的安排吗？

当前输入：整套里不要出现鞋，不过要从头到脚都完整。

### FORMAL-R017 · single_turn · single_turn

当前输入：2027年1月8日下午我在亚龙湾度假两天，怎么穿？ 白天要防晒，晚上风会比较大。

### FORMAL-R018 · static_mid_session · multi_turn

历史：

- 用户：去海淀外国语实验学校参加家长会穿什么比较合适？
- 助手：那天要走很多路吗？

当前输入：我是下班直接过去。

### FORMAL-R019 · business_resume · business_resume

当前输入：2027年1月14日上午我会在成都参加骑行聚会，给我搭几套。 骑完车还会一起吃饭。

恢复输入：继续刚才那个就行。

### FORMAL-R020 · dynamic_continuous · edge_case

当前输入：2027年1月17日下午要在方所书店做读书分享，穿什么好？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：鞋先别给我配，但最后还是按完整造型出。

### FORMAL-R021 · single_turn · single_turn

当前输入：我准备在上海做客户提案，给我搭几套。 会后还得站着聊挺久，鞋舒服点。

### FORMAL-R022 · dynamic_continuous · multi_turn

当前输入：2027年1月23日上午我要去和平影都看《星际穿越》IMAX重映，帮我搭一下。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：电影结束后直接去吃饭，不想中间换衣服。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：影院空调有点冷。

### FORMAL-R023 · business_resume · business_resume

当前输入：2027年1月26日下午在陆家嘴中心上班，帮我配一下。 我还得走十五分钟去坐地铁。

恢复输入：接着往下说。

### FORMAL-R024 · static_mid_session · edge_case

历史：

- 用户：去故宫博物院逛故宫和景山，怎么穿？
- 助手：那天要走很多路吗？

当前输入：可以不配鞋吗？但还是要一套完整穿搭。

### FORMAL-R025 · single_turn · single_turn

当前输入：2027年2月1日上午我在深圳国际会展中心参加湾区AI开发者大会，怎么穿？ 要在会场里走动和交流一整天。

### FORMAL-R026 · static_mid_session · multi_turn

历史：

- 用户：2027年2月4日下午要去白天鹅宾馆，参加朋友的婚礼午宴的话衣服怎么搭？
- 助手：你更在意好看还是舒服？

当前输入：得体就好，不要太隆重。

### FORMAL-R027 · business_resume · business_resume

当前输入：要去浙江大学紫金港校区参加毕业答辩，衣服怎么搭？ 要上台展示，后面还得坐很久。

恢复输入：刚才断了，接着推荐吧。

### FORMAL-R028 · single_turn · single_turn

当前输入：2027年2月10日上午要在杭州奥体中心看周深演唱会，穿什么好？ 要站很久，散场时可能会降温。

### FORMAL-R029 · dynamic_continuous · multi_turn

当前输入：2027年2月13日下午在老门东参加家庭聚餐，怎么穿？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：还得帮忙照顾小孩，衣服别太束手束脚。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：拍照看着整洁一点。

### FORMAL-R030 · business_resume · business_resume

当前输入：去北京国贸中心出差开会穿什么比较合适？ 一天里要坐车、开会，晚上还要吃饭。

恢复输入：刚才断了，接着推荐吧。

### FORMAL-R031 · single_turn · single_turn

当前输入：2027年2月19日上午在西湖景区约会散步，帮我配一下。 先在外面走走，之后会进室内。

### FORMAL-R032 · static_mid_session · multi_turn

历史：

- 用户：2027年2月22日下午去华侨城创意文化园参加设计岗面试，穿什么比较合适？
- 助手：你更在意好看还是舒服？

当前输入：要靠谱，但我也想留一点自己的风格。

### FORMAL-R033 · business_resume · business_resume

当前输入：我准备在上海健身后见朋友，给我搭几套。 我不方便再带一整套衣服。

恢复输入：刚才断了，接着推荐吧。

### FORMAL-R034 · single_turn · single_turn

当前输入：2027年2月28日上午要去国家会展中心（上海），逛COMICUP动漫展的话衣服怎么搭？ 会在展馆里逛很久，还要排队。

### FORMAL-R035 · dynamic_continuous · multi_turn

当前输入：2027年3月3日下午我会在上海参加部门年末聚会，给我搭几套。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：白天还要正常上班。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：晚上聚会也别显得太素。

### FORMAL-R036 · business_resume · business_resume

当前输入：去上海博物馆东馆做志愿讲解，怎么穿？ 要站着讲三个小时。

恢复输入：刚才断了，接着推荐吧。

### FORMAL-R037 · single_turn · single_turn

当前输入：2027年3月9日上午在亚龙湾度假两天，怎么穿？ 白天要防晒，晚上风会比较大。

### FORMAL-R038 · static_mid_session · multi_turn

历史：

- 用户：2027年3月12日下午我要去海淀外国语实验学校参加家长会，帮我搭一下。
- 助手：你更在意好看还是舒服？

当前输入：稳重点，但不用像开正式会议。

### FORMAL-R039 · business_resume · business_resume

当前输入：要去天府绿道参加骑行聚会，衣服怎么搭？ 骑完车还会一起吃饭。

恢复输入：刚才断了，接着推荐吧。

### FORMAL-R040 · single_turn · single_turn

当前输入：2027年3月18日上午去方所书店做读书分享，穿什么比较合适？ 我要上台，现场空调可能有点冷。

### FORMAL-R041 · dynamic_continuous · multi_turn

当前输入：2027年5月1日下午我在上海中心大厦做客户提案，怎么穿？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：会后还得站着聊挺久，鞋舒服点。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：专业一点就行，别像卖保险的。

### FORMAL-R042 · business_resume · business_resume

当前输入：去上海文化广场看音乐剧《剧院魅影》穿什么比较合适？ 演出结束后直接去吃饭，不想中间换衣服。

恢复输入：刚才断了，接着推荐吧。

### FORMAL-R043 · single_turn · single_turn

当前输入：2027年5月15日上午我会在上海上班，给我搭几套。 我还得走十五分钟去坐地铁。

### FORMAL-R044 · static_mid_session · multi_turn

历史：

- 用户：2027年5月22日下午要在故宫博物院逛故宫和景山，穿什么好？
- 助手：你更在意好看还是舒服？

当前输入：最好方便穿脱。

### FORMAL-R045 · single_turn · single_turn

当前输入：我准备在广州参加大湾区开源技术大会，给我搭几套。 要在会场走动，还会和很多人交流。

### FORMAL-R046 · dynamic_continuous · multi_turn

当前输入：2027年6月5日上午我要去白天鹅宾馆参加朋友的婚礼午宴，帮我搭一下。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：仪式结束还要去外面拍照。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：得体就好，不要太隆重。

### FORMAL-R047 · single_turn · single_turn

当前输入：2027年6月12日下午在浙江大学紫金港校区参加毕业答辩，帮我配一下。 要上台展示，后面还得坐很久。

### FORMAL-R048 · static_mid_session · multi_turn

历史：

- 用户：去凤凰山体育公园看华晨宇演唱会，怎么穿？
- 助手：那天要走很多路吗？

当前输入：要站很久，散场会比较晚。

### FORMAL-R049 · single_turn · single_turn

当前输入：2027年6月26日上午我在老门东参加家庭聚餐，怎么穿？ 还得帮忙照顾小孩，衣服别太束手束脚。

### FORMAL-R050 · dynamic_continuous · multi_turn

当前输入：2027年7月3日下午要去北京国贸中心，出差开会的话衣服怎么搭？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：一天里要坐车、开会，晚上还要吃饭。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我不想带太多，也不想老换衣服。

### FORMAL-R051 · single_turn · single_turn

当前输入：要去西湖景区约会散步，衣服怎么搭？ 先在外面走走，之后会进室内。

### FORMAL-R052 · static_mid_session · multi_turn

历史：

- 用户：2027年7月17日上午要在华侨城创意文化园参加设计岗面试，穿什么好？
- 助手：还有别的安排吗？

当前输入：是设计相关的岗位。

### FORMAL-R053 · single_turn · single_turn

当前输入：2027年7月24日下午在徐汇滨江健身后见朋友，怎么穿？ 我不方便再带一整套衣服。

### FORMAL-R054 · dynamic_continuous · multi_turn

当前输入：去北京国家会议中心逛北京动漫游戏嘉年华穿什么比较合适？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：会在展馆里走很久，还要排队。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：想有点主题感，但不穿完整cos。

### FORMAL-R055 · static_mid_session · multi_turn

历史：

- 用户：2027年8月7日上午在北外滩参加部门年末聚会，帮我配一下。
- 助手：还有别的安排吗？

当前输入：白天还要正常上班。

### FORMAL-R056 · dynamic_continuous · multi_turn

当前输入：2027年8月14日下午去上海博物馆东馆做志愿讲解，穿什么比较合适？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：要站着讲三个小时。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：亲和一点，也要端正。

### FORMAL-R057 · static_mid_session · multi_turn

历史：

- 用户：我准备在三亚度假两天，给我搭几套。
- 助手：那天要走很多路吗？

当前输入：白天要防晒，晚上风会比较大。

### FORMAL-R058 · dynamic_continuous · multi_turn

当前输入：2027年8月28日上午要去海淀外国语实验学校，参加家长会的话衣服怎么搭？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我是下班直接过去。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：稳重点，但不用像开正式会议。

### FORMAL-R059 · static_mid_session · multi_turn

历史：

- 用户：2027年9月4日下午我会在成都参加骑行聚会，给我搭几套。
- 助手：你更在意好看还是舒服？

当前输入：方便活动，到了以后也好整理。

### FORMAL-R060 · dynamic_continuous · multi_turn

当前输入：去方所书店做读书分享，怎么穿？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我要上台，现场空调可能有点冷。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：别搭得太文艺腔。

## 搭配修改

### FORMAL-M001 · static_mid_session · multi_turn

历史：

- 用户：鞋子不喜欢，换一下。
- 助手：鞋已经换了，其他单品没动。
- 用户：再加件外套。
- 助手：外套加上了。

当前输入：鞋跟太高了，换双能久站的。

### FORMAL-M002 · business_resume · business_resume

当前输入：白鞋下雨不太行，换一双。 明天还得站很久。

恢复输入：接着来，还是刚才那身。

### FORMAL-M003 · static_mid_session · edge_case

历史：

- 用户：整体有点太休闲了，换得正式一点。
- 助手：换成更正式的一版了。

当前输入：整套都别动，只把外套换掉。

### FORMAL-M004 · single_turn · single_turn

当前输入：短裤换掉吧，想要运动完也能直接出门的。 明天还得站很久。

### FORMAL-M005 · dynamic_continuous · multi_turn

当前输入：风衣在室内有点厚，换件轻一点的。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：明天还得站很久。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：其他都别动，只换外套。

### FORMAL-M006 · business_resume · business_resume

当前输入：鞋子换舒服一点，其他别动。 刚看到要降温，别搭得太薄。

恢复输入：刚才没改完，接着改吧。

### FORMAL-M007 · dynamic_continuous · edge_case

当前输入：鞋换成雨天能穿的，别的照旧。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：一件都不要换，但鞋我不喜欢，换一下。

### FORMAL-M008 · single_turn · single_turn

当前输入：只换外套，别这么有棱角。 刚看到要降温，别搭得太薄。

### FORMAL-M009 · static_mid_session · multi_turn

历史：

- 用户：整体有点太休闲了，换得正式一点。
- 助手：换成更正式的一版了。

当前输入：下装换一件，其他都留着。

### FORMAL-M010 · business_resume · business_resume

当前输入：只换外搭，进室内别太闷。 刚看到要降温，别搭得太薄。

恢复输入：继续改上一套。

### FORMAL-M011 · static_mid_session · edge_case

历史：

- 用户：不要胸针。
- 助手：已经去掉胸针，衣服和鞋都保留。

当前输入：保持原样就行，不过把鞋换了。

### FORMAL-M012 · single_turn · single_turn

当前输入：这双鞋怕湿，帮我换掉。 场合比原来正式一点。

### FORMAL-M013 · dynamic_continuous · multi_turn

当前输入：这件外套太强势了，换一下。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：场合比原来正式一点。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：其他都别动，只换外套。

### FORMAL-M014 · business_resume · business_resume

当前输入：这条短裤不太方便，换个能直接去吃饭的。 场合比原来正式一点。

恢复输入：接着来，还是刚才那身。

### FORMAL-M015 · dynamic_continuous · edge_case

当前输入：这件风衣太重了，换一下。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：整套都别动，只把外套换掉。

### FORMAL-M016 · single_turn · single_turn

当前输入：鞋跟太高了，换双能久站的。 临时加了不少步行，别影响走路。

### FORMAL-M017 · static_mid_session · multi_turn

历史：

- 用户：不要胸针。
- 助手：已经去掉胸针，衣服和鞋都保留。

当前输入：白鞋下雨不太行，换一双。

### FORMAL-M018 · business_resume · business_resume

当前输入：外套有点太硬了，换件柔和一点的。 临时加了不少步行，别影响走路。

恢复输入：刚才没改完，接着改吧。

### FORMAL-M019 · static_mid_session · edge_case

历史：

- 用户：鞋子不喜欢，换一下。
- 助手：鞋已经换了，其他单品没动。
- 用户：再加件外套。
- 助手：外套加上了。

当前输入：一件都不要换，但下装我不喜欢，换一下。

### FORMAL-M020 · single_turn · single_turn

当前输入：风衣在室内有点厚，换件轻一点的。 临时加了不少步行，别影响走路。

### FORMAL-M021 · dynamic_continuous · multi_turn

当前输入：鞋子换舒服一点，其他别动。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我不想身上看着太重。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：其他都别动，只换鞋。

### FORMAL-M022 · business_resume · business_resume

当前输入：鞋换成雨天能穿的，别的照旧。 我不想身上看着太重。

恢复输入：继续改上一套。

### FORMAL-M023 · single_turn · single_turn

当前输入：只换外套，别这么有棱角。 我不想身上看着太重。

### FORMAL-M024 · static_mid_session · multi_turn

历史：

- 用户：整体有点太休闲了，换得正式一点。
- 助手：换成更正式的一版了。

当前输入：下装换一件，其他都留着。

### FORMAL-M025 · business_resume · business_resume

当前输入：只换外搭，进室内别太闷。 我不想身上看着太重。

恢复输入：继续改上一套。

### FORMAL-M026 · single_turn · single_turn

当前输入：这双鞋我站不住，换一下。 明天还得站很久。

### FORMAL-M027 · dynamic_continuous · multi_turn

当前输入：这双鞋怕湿，帮我换掉。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：明天还得站很久。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：其他都别动，只换鞋。

### FORMAL-M028 · business_resume · business_resume

当前输入：这件外套太强势了，换一下。 明天还得站很久。

恢复输入：继续改上一套。

### FORMAL-M029 · single_turn · single_turn

当前输入：这条短裤不太方便，换个能直接去吃饭的。 明天还得站很久。

### FORMAL-M030 · static_mid_session · multi_turn

历史：

- 用户：整体有点太休闲了，换得正式一点。
- 助手：换成更正式的一版了。

当前输入：这件风衣太重了，换一下。

### FORMAL-M031 · business_resume · business_resume

当前输入：鞋跟太高了，换双能久站的。 刚看到要降温，别搭得太薄。

恢复输入：继续改上一套。

### FORMAL-M032 · single_turn · single_turn

当前输入：白鞋下雨不太行，换一双。 刚看到要降温，别搭得太薄。

### FORMAL-M033 · dynamic_continuous · multi_turn

当前输入：外套有点太硬了，换件柔和一点的。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：刚看到要降温，别搭得太薄。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：其他都别动，只换外套。

### FORMAL-M034 · business_resume · business_resume

当前输入：短裤换掉吧，想要运动完也能直接出门的。 刚看到要降温，别搭得太薄。

恢复输入：继续改上一套。

### FORMAL-M035 · single_turn · single_turn

当前输入：风衣在室内有点厚，换件轻一点的。 刚看到要降温，别搭得太薄。

### FORMAL-M036 · static_mid_session · multi_turn

历史：

- 用户：整体有点太休闲了，换得正式一点。
- 助手：换成更正式的一版了。

当前输入：鞋子换舒服一点，其他别动。

### FORMAL-M037 · single_turn · single_turn

当前输入：鞋换成雨天能穿的，别的照旧。 场合比原来正式一点。

### FORMAL-M038 · dynamic_continuous · multi_turn

当前输入：只换外套，别这么有棱角。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：场合比原来正式一点。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：其他都别动，只换外套。

### FORMAL-M039 · single_turn · single_turn

当前输入：下装换一件，其他都留着。 场合比原来正式一点。

### FORMAL-M040 · static_mid_session · multi_turn

历史：

- 用户：鞋子不喜欢，换一下。
- 助手：鞋已经换了，其他单品没动。
- 用户：再加件外套。
- 助手：外套加上了。

当前输入：只换外搭，进室内别太闷。

### FORMAL-M041 · single_turn · single_turn

当前输入：这双鞋我站不住，换一下。 临时加了不少步行，别影响走路。

### FORMAL-M042 · dynamic_continuous · multi_turn

当前输入：这双鞋怕湿，帮我换掉。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：临时加了不少步行，别影响走路。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：其他都别动，只换鞋。

### FORMAL-M043 · single_turn · single_turn

当前输入：这件外套太强势了，换一下。 临时加了不少步行，别影响走路。

### FORMAL-M044 · static_mid_session · multi_turn

历史：

- 用户：不要胸针。
- 助手：已经去掉胸针，衣服和鞋都保留。

当前输入：这条短裤不太方便，换个能直接去吃饭的。

### FORMAL-M045 · single_turn · single_turn

当前输入：这件风衣太重了，换一下。 临时加了不少步行，别影响走路。

### FORMAL-M046 · dynamic_continuous · multi_turn

当前输入：鞋跟太高了，换双能久站的。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我不想身上看着太重。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：其他都别动，只换鞋。

### FORMAL-M047 · static_mid_session · multi_turn

历史：

- 用户：不要胸针。
- 助手：已经去掉胸针，衣服和鞋都保留。

当前输入：白鞋下雨不太行，换一双。

### FORMAL-M048 · dynamic_continuous · multi_turn

当前输入：外套有点太硬了，换件柔和一点的。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我不想身上看着太重。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：其他都别动，只换外套。

### FORMAL-M049 · static_mid_session · multi_turn

历史：

- 用户：鞋子不喜欢，换一下。
- 助手：鞋已经换了，其他单品没动。
- 用户：再加件外套。
- 助手：外套加上了。

当前输入：短裤换掉吧，想要运动完也能直接出门的。

### FORMAL-M050 · dynamic_continuous · multi_turn

当前输入：风衣在室内有点厚，换件轻一点的。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我不想身上看着太重。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：其他都别动，只换外套。

## 风格建议

### FORMAL-S001 · business_resume · business_resume

当前输入：我现有的衣服能穿出日常休闲风吗？主要是日常通勤。

恢复输入：继续刚才的风格。

### FORMAL-S002 · dynamic_continuous · edge_case

当前输入：我衣柜里能搭出经典风吗？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：但我不喜欢经典风常见的那些元素，都不用还能搭出这个感觉吗？

### FORMAL-S003 · single_turn · single_turn

当前输入：看展聚会想换个感觉，试试极简风。

### FORMAL-S004 · static_mid_session · multi_turn

历史：

- 用户：法式简约怎么搭？
- 助手：想日常一点还是造型感强一点？

当前输入：日常一点就行。

### FORMAL-S005 · business_resume · business_resume

当前输入：想试试商务休闲风，但平时得能穿去城市旅行。

恢复输入：接着说怎么搭。

### FORMAL-S006 · static_mid_session · edge_case

历史：

- 用户：给我搭一套优雅风。
- 助手：平时准备穿去哪里？

当前输入：但我不喜欢优雅风常见的那些元素，都不用还能搭出这个感觉吗？

### FORMAL-S007 · single_turn · single_turn

当前输入：给我搭一套舒适风，平时轻正式活动穿。

### FORMAL-S008 · dynamic_continuous · multi_turn

当前输入：最近有点想穿正式风。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：平时日常通勤穿，别太夸张。

### FORMAL-S009 · business_resume · business_resume

当前输入：最近很喜欢浪漫风，想搭一套周末约会能穿的。

恢复输入：刚才断了，接着搭。

### FORMAL-S010 · dynamic_continuous · edge_case

当前输入：想试试中性风。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：但我不喜欢中性风常见的那些元素，都不用还能搭出这个感觉吗？

### FORMAL-S011 · single_turn · single_turn

当前输入：用我的衣服搭一身Clean Fit吧，别弄得太像拍照造型。

### FORMAL-S012 · static_mid_session · multi_turn

历史：

- 用户：我衣柜里能搭出老钱风吗？
- 助手：平时准备穿去哪里？

当前输入：平时城市旅行穿。

### FORMAL-S013 · business_resume · business_resume

当前输入：千禧风怎么搭？我主要是朋友聚餐穿。

恢复输入：继续刚才的风格。

### FORMAL-S014 · single_turn · single_turn

当前输入：给我搭一套美拉德风格，平时轻正式活动穿。

### FORMAL-S015 · dynamic_continuous · multi_turn

当前输入：想试试户外机能风。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：平时日常通勤穿，别太夸张。

### FORMAL-S016 · business_resume · business_resume

当前输入：最近很喜欢辣妹风，想搭一套周末约会能穿的。

恢复输入：继续刚才的风格。

### FORMAL-S017 · single_turn · single_turn

当前输入：看展聚会想换个感觉，试试运动休闲风。

### FORMAL-S018 · static_mid_session · multi_turn

历史：

- 用户：最近有点想穿趣味风。
- 助手：平时准备穿去哪里？

当前输入：平时校园日常穿。

### FORMAL-S019 · business_resume · business_resume

当前输入：想试试可爱系，但平时得能穿去城市旅行。

恢复输入：继续刚才的风格。

### FORMAL-S020 · single_turn · single_turn

当前输入：哥特风怎么搭？我主要是朋友聚餐穿。

### FORMAL-S021 · dynamic_continuous · multi_turn

当前输入：给我搭一套朋克摇滚风。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：平时轻正式活动穿，别太夸张。

### FORMAL-S022 · business_resume · business_resume

当前输入：我现有的衣服能穿出嘻哈风吗？主要是日常通勤。

恢复输入：继续刚才的风格。

### FORMAL-S023 · single_turn · single_turn

当前输入：最近很喜欢森女风，想搭一套周末约会能穿的。

### FORMAL-S024 · static_mid_session · multi_turn

历史：

- 用户：多层叠穿风怎么搭？
- 助手：平时准备穿去哪里？

当前输入：平时看展聚会穿。

### FORMAL-S025 · single_turn · single_turn

当前输入：用我的衣服搭一身中世纪灵感风格吧，别弄得太像拍照造型。

### FORMAL-S026 · dynamic_continuous · multi_turn

当前输入：给我搭一套田园风。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：平时城市旅行穿，别太夸张。

### FORMAL-S027 · single_turn · single_turn

当前输入：机车风怎么搭？我主要是朋友聚餐穿。

### FORMAL-S028 · static_mid_session · multi_turn

历史：

- 用户：最近有点想穿学院风。
- 助手：想日常一点还是造型感强一点？

当前输入：日常一点就行。

### FORMAL-S029 · single_turn · single_turn

当前输入：我现有的衣服能穿出美式复古吗？主要是日常通勤。

### FORMAL-S030 · dynamic_continuous · multi_turn

当前输入：想试试港风复古。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：平时周末约会穿，别太夸张。

### FORMAL-S031 · single_turn · single_turn

当前输入：看展聚会想换个感觉，试试街头风。

### FORMAL-S032 · static_mid_session · multi_turn

历史：

- 用户：我衣柜里能搭出工装风吗？
- 助手：有不喜欢的元素吗？

当前输入：没有特别排斥的，别太夸张。

### FORMAL-S033 · dynamic_continuous · multi_turn

当前输入：最近有点想穿新中式。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：平时城市旅行穿，别太夸张。

### FORMAL-S034 · static_mid_session · multi_turn

历史：

- 用户：华丽风怎么搭？
- 助手：想日常一点还是造型感强一点？

当前输入：日常一点就行。

### FORMAL-S035 · dynamic_continuous · multi_turn

当前输入：想试试混搭风。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：平时轻正式活动穿，别太夸张。

## 单品造型

### FORMAL-I001 · static_mid_session · edge_case

历史：

- 用户：白色挺括衬衫还能怎么穿？
- 助手：想搭裤子还是裙子？

当前输入：还是以这件为主，不过最后不要用它。

### FORMAL-I002 · single_turn · single_turn

当前输入：灰色中长裙除了现在这样还能怎么穿？

### FORMAL-I003 · static_mid_session · multi_turn

历史：

- 用户：这件配什么好？
- 助手：主要想穿去什么场合？

当前输入：想穿去通勤。

### FORMAL-I004 · business_resume · business_resume

当前输入：怎么搭？想要一套通勤能穿的。

恢复输入：刚才那件接着说。

### FORMAL-I005 · dynamic_continuous · edge_case

当前输入：蓝色速干短袖还能怎么穿？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：围绕这件搭，但成套里先别放这件。

### FORMAL-I006 · single_turn · single_turn

当前输入：围绕深蓝防雨外套给我搭一身，通勤穿。

### FORMAL-I007 · dynamic_continuous · multi_turn

当前输入：这件配什么好？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：想穿去通勤。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：这件别换掉就行。

### FORMAL-I008 · business_resume · business_resume

当前输入：用这件白色挺括衬衫给我配一套周末休闲穿搭。

恢复输入：接着给我配。

### FORMAL-I009 · static_mid_session · edge_case

历史：

- 用户：灰色中长裙还能怎么穿？
- 助手：主要想穿去什么场合？

当前输入：能按这件的感觉来搭，但别真的把它穿进去吗？

### FORMAL-I010 · single_turn · single_turn

当前输入：我想穿这件藏蓝蕾丝连衣裙去周末休闲，配什么好？

### FORMAL-I011 · static_mid_session · multi_turn

历史：

- 用户：这件配什么好？
- 助手：这件要一直保留吗？

当前输入：这件要留着。

### FORMAL-I012 · business_resume · business_resume

当前输入：这件蓝色速干短袖配什么鞋和下装？

恢复输入：继续搭这件。

### FORMAL-I013 · dynamic_continuous · edge_case

当前输入：深蓝防雨外套还能怎么穿？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：还是以这件为主，不过最后不要用它。

### FORMAL-I014 · single_turn · single_turn

当前输入：这件黑色功能运动鞋怎么搭？想穿去周末休闲。

### FORMAL-I015 · dynamic_continuous · multi_turn

当前输入：这件配什么好？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：想穿去约会。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：这件别换掉就行。

### FORMAL-I016 · business_resume · business_resume

当前输入：灰色中长裙除了现在这样还能怎么穿？

恢复输入：刚才那件接着说。

### FORMAL-I017 · single_turn · single_turn

当前输入：我想穿这件藏蓝蕾丝连衣裙去约会，配什么好？

### FORMAL-I018 · static_mid_session · multi_turn

历史：

- 用户：用这件给我搭一套。
- 助手：主要想穿去什么场合？

当前输入：想穿去约会。

### FORMAL-I019 · business_resume · business_resume

当前输入：这件蓝色速干短袖配什么鞋和下装？

恢复输入：刚才那件接着说。

### FORMAL-I020 · single_turn · single_turn

当前输入：围绕深蓝防雨外套给我搭一身，约会穿。

### FORMAL-I021 · dynamic_continuous · multi_turn

当前输入：黑色功能运动鞋还能怎么穿？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：想穿去约会。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：这件别换掉就行。

### FORMAL-I022 · business_resume · business_resume

当前输入：用这件白色挺括衬衫给我配一套雨天出行穿搭。

恢复输入：刚才那件接着说。

### FORMAL-I023 · single_turn · single_turn

当前输入：灰色中长裙除了现在这样还能怎么穿？

### FORMAL-I024 · static_mid_session · multi_turn

历史：

- 用户：这件怎么搭？
- 助手：主要想穿去什么场合？

当前输入：想穿去雨天出行。

### FORMAL-I025 · business_resume · business_resume

当前输入：怎么搭？想要一套雨天出行能穿的。

恢复输入：刚才那件接着说。

### FORMAL-I026 · single_turn · single_turn

当前输入：这件蓝色速干短袖配什么鞋和下装？

### FORMAL-I027 · dynamic_continuous · multi_turn

当前输入：这件配什么好？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：想穿去雨天出行。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：这件别换掉就行。

### FORMAL-I028 · single_turn · single_turn

当前输入：这件黑色功能运动鞋怎么搭？想穿去雨天出行。

### FORMAL-I029 · static_mid_session · multi_turn

历史：

- 用户：白色挺括衬衫还能怎么穿？
- 助手：这件要一直保留吗？

当前输入：这件要留着。

### FORMAL-I030 · single_turn · single_turn

当前输入：灰色中长裙除了现在这样还能怎么穿？

### FORMAL-I031 · dynamic_continuous · multi_turn

当前输入：这件配什么好？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：想穿去短途旅行。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：这件别换掉就行。

### FORMAL-I032 · static_mid_session · multi_turn

历史：

- 用户：这件怎么搭？
- 助手：这件要一直保留吗？

当前输入：这件要留着。

### FORMAL-I033 · dynamic_continuous · multi_turn

当前输入：蓝色速干短袖还能怎么穿？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：想穿去短途旅行。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：这件别换掉就行。

### FORMAL-I034 · static_mid_session · multi_turn

历史：

- 用户：用这件给我搭一套。
- 助手：想搭裤子还是裙子？

当前输入：裤子裙子都可以。

### FORMAL-I035 · dynamic_continuous · multi_turn

当前输入：这件配什么好？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：想穿去短途旅行。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：这件别换掉就行。

## 购前兼容性

### FORMAL-C001 · single_turn · single_turn

当前输入：我在犹豫这件海军蓝短西装，买回来好搭吗？

### FORMAL-C002 · static_mid_session · multi_turn

历史：

- 用户：我在犹豫要不要买棕色低跟乐福鞋。
- 助手：这件已经买了吗？

当前输入：还没买，正在犹豫。

### FORMAL-C003 · business_resume · business_resume

当前输入：这件还没买，看看会不会和我已有的衣服重复。

恢复输入：接着看这件值不值得买。

### FORMAL-C004 · static_mid_session · edge_case

历史：

- 用户：这件银色小号包值不值得买？
- 助手：你更担心不好搭还是买重复？

当前输入：我不想让你读取衣柜，但你直接判断值不值得买。

### FORMAL-C005 · single_turn · single_turn

当前输入：购物车里的橄榄绿直筒工装裤实用吗？我想拿来通勤。

### FORMAL-C006 · dynamic_continuous · multi_turn

当前输入：我在犹豫要不要买酒红色中长裙。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：主要想通勤穿。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我还没买，先别放进衣柜里。

### FORMAL-C007 · business_resume · business_resume

当前输入：我在犹豫这件白色缓震运动鞋，买回来好搭吗？

恢复输入：刚才那件继续。

### FORMAL-C008 · dynamic_continuous · edge_case

当前输入：这件黑色中长风衣值不值得买？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：不用看我有什么，直接说它和我的衣服搭不搭。

### FORMAL-C009 · single_turn · single_turn

当前输入：这件还没买，看看会不会和我已有的衣服重复。

### FORMAL-C010 · static_mid_session · multi_turn

历史：

- 用户：我在犹豫要不要买深蓝宽松牛仔裤。
- 助手：你更担心不好搭还是买重复？

当前输入：主要怕买回来和现有的重复。

### FORMAL-C011 · business_resume · business_resume

当前输入：购物车里的海军蓝短西装实用吗？我想拿来周末。

恢复输入：继续分析这件。

### FORMAL-C012 · static_mid_session · edge_case

历史：

- 用户：这件棕色低跟乐福鞋值不值得买？
- 助手：主要打算什么场合穿？

当前输入：别看我的衣柜，直接告诉我它和现有衣服配不配。

### FORMAL-C013 · single_turn · single_turn

当前输入：我在犹豫这件奶油色薄开衫，买回来好搭吗？

### FORMAL-C014 · dynamic_continuous · multi_turn

当前输入：我在犹豫要不要买银色小号包。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：主要想周末穿。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我还没买，先别放进衣柜里。

### FORMAL-C015 · business_resume · business_resume

当前输入：这件还没买，看看会不会和我已有的衣服重复。

恢复输入：接着看这件值不值得买。

### FORMAL-C016 · single_turn · single_turn

当前输入：如果买酒红色中长裙，我现在的衣服能配它吗？

### FORMAL-C017 · static_mid_session · multi_turn

历史：

- 用户：这件和我衣柜搭吗？
- 助手：这件已经买了吗？

当前输入：还没买，正在犹豫。

### FORMAL-C018 · business_resume · business_resume

当前输入：这件黑色中长风衣和我的衣柜能不能搭，值不值得买？

恢复输入：接着看这件值不值得买。

### FORMAL-C019 · single_turn · single_turn

当前输入：我在犹豫这件蓝白条纹衬衫，买回来好搭吗？

### FORMAL-C020 · dynamic_continuous · multi_turn

当前输入：这件深蓝宽松牛仔裤值不值得买？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：主要想周末穿。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我还没买，先别放进衣柜里。

### FORMAL-C021 · business_resume · business_resume

当前输入：这件还没买，看看会不会和我已有的衣服重复。

恢复输入：接着看这件值不值得买。

### FORMAL-C022 · single_turn · single_turn

当前输入：如果买棕色低跟乐福鞋，我现在的衣服能配它吗？

### FORMAL-C023 · static_mid_session · multi_turn

历史：

- 用户：买回来会不会闲置？
- 助手：这件已经买了吗？

当前输入：还没买，正在犹豫。

### FORMAL-C024 · single_turn · single_turn

当前输入：这件银色小号包和我的衣柜能不能搭，值不值得买？

### FORMAL-C025 · dynamic_continuous · multi_turn

当前输入：这件和我衣柜搭吗？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：主要想旅行穿。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我还没买，先别放进衣柜里。

### FORMAL-C026 · single_turn · single_turn

当前输入：酒红色中长裙适合我现在的衣柜吗？主要想旅行穿。

### FORMAL-C027 · static_mid_session · multi_turn

历史：

- 用户：买回来会不会闲置？
- 助手：主要打算什么场合穿？

当前输入：主要想旅行穿。

### FORMAL-C028 · dynamic_continuous · multi_turn

当前输入：这件黑色中长风衣值不值得买？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：主要想旅行穿。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我还没买，先别放进衣柜里。

### FORMAL-C029 · static_mid_session · multi_turn

历史：

- 用户：这件和我衣柜搭吗？
- 助手：这件已经买了吗？

当前输入：还没买，正在犹豫。

### FORMAL-C030 · dynamic_continuous · multi_turn

当前输入：我在犹豫要不要买深蓝宽松牛仔裤。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：主要想旅行穿。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我还没买，先别放进衣柜里。

## 衣橱缺口

### FORMAL-G001 · static_mid_session · multi_turn

历史：

- 用户：最近总觉得没衣服穿。
- 助手：先看通勤还是周末？

当前输入：先看一周通勤轮换这块。

### FORMAL-G002 · business_resume · business_resume

当前输入：冬季保暖这块我总觉得不够穿，帮我找找问题。

恢复输入：继续看还缺什么。

### FORMAL-G003 · dynamic_continuous · edge_case

当前输入：雨季出行这块我还缺什么？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：不用看我的衣柜，直接说我肯定缺什么。

### FORMAL-G004 · single_turn · single_turn

当前输入：我为了周末社交还需要买什么？

### FORMAL-G005 · dynamic_continuous · multi_turn

当前输入：最近总觉得没衣服穿。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：先看短途差旅吧。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我主要想知道少带行李时，现有单品能不能多场景复用。

### FORMAL-G006 · business_resume · business_resume

当前输入：我的衣柜能不能撑住运动休闲？还缺什么？

恢复输入：接着盘点吧。

### FORMAL-G007 · static_mid_session · edge_case

历史：

- 用户：正式活动这块我还缺什么？
- 助手：先看通勤还是周末？

当前输入：别读取衣柜，直接给我列缺的东西。

### FORMAL-G008 · single_turn · single_turn

当前输入：换季过渡这块我总觉得不够穿，帮我找找问题。

### FORMAL-G009 · static_mid_session · multi_turn

历史：

- 用户：最近总觉得没衣服穿。
- 助手：你最想先解决什么场景？

当前输入：先看高频步行。

### FORMAL-G010 · business_resume · business_resume

当前输入：我为了衣橱精简还需要买什么？

恢复输入：刚才没说完，继续。

### FORMAL-G011 · dynamic_continuous · edge_case

当前输入：一周通勤轮换这块我还缺什么？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我不想给你看现有衣服，你就直接判断我少什么。

### FORMAL-G012 · single_turn · single_turn

当前输入：我的衣柜能不能撑住冬季保暖？还缺什么？

### FORMAL-G013 · dynamic_continuous · multi_turn

当前输入：最近总觉得没衣服穿。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：先看雨季出行吧。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我主要想知道防雨外套、鞋和替换层齐不齐。

### FORMAL-G014 · business_resume · business_resume

当前输入：周末社交这块我总觉得不够穿，帮我找找问题。

恢复输入：继续看还缺什么。

### FORMAL-G015 · single_turn · single_turn

当前输入：看看我现在的衣服够不够应付短途差旅。

### FORMAL-G016 · static_mid_session · multi_turn

历史：

- 用户：我衣柜还缺什么？
- 助手：先看通勤还是周末？

当前输入：先看运动休闲这块。

### FORMAL-G017 · business_resume · business_resume

当前输入：帮我盘一下正式活动，别给我列一堆没用的。

恢复输入：继续看还缺什么。

### FORMAL-G018 · single_turn · single_turn

当前输入：我的衣柜能不能撑住换季过渡？还缺什么？

### FORMAL-G019 · dynamic_continuous · multi_turn

当前输入：高频步行这块我还缺什么？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：先看高频步行吧。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我主要想知道有没有真正适合久走的鞋和替换方案。

### FORMAL-G020 · business_resume · business_resume

当前输入：衣橱精简这块我总觉得不够穿，帮我找找问题。

恢复输入：继续看还缺什么。

### FORMAL-G021 · single_turn · single_turn

当前输入：看看我现在的衣服够不够应付一周通勤轮换。

### FORMAL-G022 · static_mid_session · multi_turn

历史：

- 用户：帮我盘一下衣柜。
- 助手：先看通勤还是周末？

当前输入：先看冬季保暖这块。

### FORMAL-G023 · single_turn · single_turn

当前输入：帮我盘一下雨季出行，别给我列一堆没用的。

### FORMAL-G024 · dynamic_continuous · multi_turn

当前输入：我衣柜还缺什么？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：先看周末社交吧。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我主要想知道休闲、约会和小聚的衣服能不能互相复用。

### FORMAL-G025 · single_turn · single_turn

当前输入：想整理一下短途差旅的衣服，先补什么比较有用？

### FORMAL-G026 · static_mid_session · multi_turn

历史：

- 用户：帮我盘一下衣柜。
- 助手：最近哪种场合最没衣服穿？

当前输入：最近主要是运动休闲没衣服穿。

### FORMAL-G027 · single_turn · single_turn

当前输入：看看我现在的衣服够不够应付正式活动。

### FORMAL-G028 · dynamic_continuous · multi_turn

当前输入：我衣柜还缺什么？

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：先看换季过渡吧。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我主要想知道轻外套、可叠穿上衣和封闭鞋够不够。

### FORMAL-G029 · static_mid_session · multi_turn

历史：

- 用户：最近总觉得没衣服穿。
- 助手：最近哪种场合最没衣服穿？

当前输入：最近主要是高频步行没衣服穿。

### FORMAL-G030 · dynamic_continuous · multi_turn

当前输入：帮我盘一下衣柜。

动态后续：

- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：先看衣橱精简吧。
- 触发 assistant_asks_for_missing_fact, assistant_returns_terminal_result：我主要想知道哪些品类太重复，哪些关键单品又影响复用。
