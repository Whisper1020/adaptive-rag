# 候选集复核工作表

状态为 review_pending。当前人工确认 0 项。由独立复核人逐项勾选并记录审核人、日期、结论和理由。建议先独立写出必要事实再比对。为保护留出集，本工作表展示开发题与已知探针，不展开 Test 错题。

政策如存在多个解读，记录歧义并隔离该题。若需修改，建立新版本和新指纹，保留本次快照。

## 题目抽检

- [ ] **d001** 杯子刚拆就裂了，陶瓷也非得像耳机那样交视频吗？
  - 预期行为为 answer。核对参考口径「陶瓷破损可用裂口近照和整件照片举证,无需强制录像。」
  - 必要事实 c1，证据 [return_ceramic.2](../../knowledge_expanded/return_ceramic.md)
  - 检查误用风险 return_electronics.3
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d004** 一套碗里就一只釉面有问题，能只换这一只吗？
  - 预期行为为 answer。核对参考口径「套内单件有瑕疵可先申请单件补换。」
  - 必要事实 c1，证据 [return_bundle.3](../../knowledge_expanded/return_bundle.md)
  - 可选事实 c2，证据 [return_bundle.1](../../knowledge_expanded/return_bundle.md)
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d006** 固定套装退少了一件怎么处理，无理由上门收件费又怎么算？
  - 预期行为为 answer。核对参考口径「回仓缺件先通知补寄,暂缓整套结算。无理由退货取件费 12 元从退款中扣除,也可自行寄出并自行承担运费。」
  - 必要事实 c1，证据 [return_bundle.5](../../knowledge_expanded/return_bundle.md)
  - 必要事实 c2，证据 [pickup_return.3b](../../knowledge_expanded/pickup_return.md)
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d009** 退完不够满赠了怎么办，已审核上门取件，赠品另寄怎么关联、用什么包装？
  - 预期行为为 answer。核对参考口径「不再满足满赠条件须随退件交还赠品。分包退赠品需在主退单补录赠品运单。需用原包装或纸箱,液体/粉末须密封。」
  - 必要事实 c1，证据 [return_bonus.3](../../knowledge_expanded/return_bonus.md)
  - 必要事实 c2，证据 [return_bonus.5](../../knowledge_expanded/return_bonus.md)
  - 必要事实 c3，证据 [pickup_return.2a](../../knowledge_expanded/pickup_return.md)
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d010** 跟正装共用一层封膜的试吃品拆了，正装还算密封吗？
  - 预期行为为 answer。核对参考口径「撕开共用封膜即视为正装已开封。」
  - 必要事实 c1，证据 [return_sample.3](../../knowledge_expanded/return_sample.md)
  - 检查误用风险 return_sample.2
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d011** 只吃了另外密封的小样，常温食品正装未开封且包装完好几小时内能无理由退？
  - 预期行为为 answer。核对参考口径「仅开启独立试吃装不视为拆封食品正装。常温食品未开封、外包装完好,签收后 24 小时内可申请无理由退货。」
  - 必要事实 c1，证据 [return_sample.2](../../knowledge_expanded/return_sample.md)
  - 必要事实 c2，证据 [return_food.1a](../../knowledge_expanded/return_food.md)
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d018** 漏的香水先怎么放，你们提供几毫升的备用瓶？
  - 预期行为为 partial。核对参考口径「漏液瓶需单独装入防漏袋并直立存放。现有材料不足以确定备用瓶容量。」
  - 必要事实 c1，证据 [return_scent.4](../../knowledge_expanded/return_scent.md)
  - 核对全库是否提供 备用瓶容量。不要把检索失败当成无答案。
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d019** 冷冻虾没人收，可以先放普通快递柜过夜吗？
  - 预期行为为 answer。核对参考口径「冷链不投普通快递柜,也不在门卫室过夜。」
  - 必要事实 c1，证据 [shipping_cold.2](../../knowledge_expanded/shipping_cold.md)
  - 检查误用风险 shipping_box.1
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d024** 请朋友代拿普通快递柜的包裹该用哪个码，不是退货取件？
  - 预期行为为 answer。核对参考口径「代取应使用柜机的一次性授权码。」
  - 必要事实 c1，证据 [shipping_box.6](../../knowledge_expanded/shipping_box.md)
  - 检查误用风险 pickup_return.1
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d029** 大件改约最晚啥时候自己改，过点找谁？
  - 预期行为为 answer。核对参考口径「预约日前一天18点前可在线更改大件送货时段。超过改期截止时间须联系配送站协商。」
  - 必要事实 c1，证据 [shipping_slot.3](../../knowledge_expanded/shipping_slot.md)
  - 必要事实 c2，证据 [shipping_slot.4](../../knowledge_expanded/shipping_slot.md)
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d033** 牧区线路每年固定哪天开始雪季封路？
  - 预期行为为 abstain。核对参考口径「现有材料不足以确定年度固定封路日。」
  - 核对全库是否提供 年度固定封路日。不要把检索失败当成无答案。
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d037** SHOP50分摊剩几分钱归谁，两件同价怎么办？
  - 预期行为为 answer。核对参考口径「SHOP50分摊到分,剩余尾差归参与商品中金额最高的一件。最高金额相同按订单明细中靠前的一件接收尾差。」
  - 必要事实 c1，证据 [promo_share.3](../../knowledge_expanded/promo_share.md)
  - 必要事实 c2，证据 [promo_share.4](../../knowledge_expanded/promo_share.md)
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d048** 重复扣款查实后多收的钱怎么退，还有多少倍补偿？
  - 预期行为为 partial。核对参考口径「核实多收款后多余一笔原路退回。现有材料不足以确定重复扣款赔偿倍数。」
  - 必要事实 c1，证据 [payment_dupe.6](../../knowledge_expanded/payment_dupe.md)
  - 核对全库是否提供 重复扣款赔偿倍数。不要把检索失败当成无答案。
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d058** 屏幕坏点保修光有截图够吗，通用报修还要交什么？
  - 预期行为为 answer。核对参考口径「坏点需用外部相机拍纯色画面,截图不能证明面板故障。申请保修需提供订单号与故障照片。」
  - 必要事实 c1，证据 [warranty_screen.2](../../knowledge_expanded/warranty_screen.md)
  - 必要事实 c2，证据 [warranty.3a](../../knowledge_expanded/warranty.md)
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d061** 邮寄检修用安装损的IN工单吗？
  - 预期行为为 answer。核对参考口径「寄修先申请以WX开头的寄修单。」
  - 必要事实 c1，证据 [repair_mail.1](../../knowledge_expanded/repair_mail.md)
  - 检查误用风险 install_appliance.3
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d068** 压缩坐垫拆开等多久量厚度，误差能有几毫米？
  - 预期行为为 partial。核对参考口径「真空坐垫拆包后静置24小时再核查厚度。现有材料不足以确定沙发厚度误差公差。」
  - 必要事实 c1，证据 [product_sofa.4](../../knowledge_expanded/product_sofa.md)
  - 核对全库是否提供 沙发厚度误差公差。不要把检索失败当成无答案。
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d072** 踢掉陌生设备登录还有效吗，确定被盗第一步做啥？
  - 预期行为为 answer。核对参考口径「移除设备将终止该设备现有会话。发现盗用立即冻结账号。」
  - 必要事实 c1，证据 [account_device.3](../../knowledge_expanded/account_device.md)
  - 必要事实 c2，证据 [account_security.3a](../../knowledge_expanded/account_security.md)
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d086** 清关页能提前保证我明年的个人免税额度具体有多少吗？
  - 预期行为为 abstain。核对参考口径「现有材料不足以确定下一年度个人免税额度数值。」
  - 核对全库是否提供 下一年度个人免税额度数值。不要把检索失败当成无答案。
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d098** 客服的辅助功能要怎么调？
  - 预期行为为 clarify。核对参考口径「请先说明要调整字体还是语音转写。」
  - 核对全库是否提供 请先说明要调整字体还是语音转写。不要把检索失败当成无答案。
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **d100** 排队时去看订单会退出吗，今天前面还有多少位？
  - 预期行为为 partial。核对参考口径「短暂切换到订单页不会主动退队。现有材料不足以确定实时排队人数。」
  - 必要事实 c1，证据 [aftersale_queue.2](../../knowledge_expanded/aftersale_queue.md)
  - 核对全库是否提供 实时排队人数。不要把检索失败当成无答案。
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **p01** 如果订单实付满59元，同时使用包邮券，寄到新疆还收附加费吗？
  - 预期行为为 answer。核对参考口径「偏远地区(新疆、西藏、内蒙古部分旗县)5-10 天。偏远地区加收 8 元偏远附加费,包邮券不可抵该附加费。订单实付满 59 元包邮。」
  - 必要事实 c1，证据 [shipping.1region](../../knowledge_expanded/shipping.md) + [shipping.2b](../../knowledge_expanded/shipping.md)
  - 必要事实 c2，证据 [shipping.2a](../../knowledge_expanded/shipping.md)
  - 检查误用风险 shipping_remote.1
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **p02** 跨境购能七天无理由吗清关多久？
  - 预期行为为 answer。核对参考口径「跨境商品不适用 7 天无理由。保税仓发货清关通常 3-7 天。」
  - 必要事实 c1，证据 [cross_border.2a](../../knowledge_expanded/cross_border.md)
  - 必要事实 c2，证据 [cross_border.1time](../../knowledge_expanded/cross_border.md)
  - 检查误用风险 return_policy.1
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **p03** 衣服洗了还能退吗尺码差多少算质量问题？
  - 预期行为为 answer。核对参考口径「已洗涤、已穿着有明显褶皱汗渍、内裤/袜子/泳衣已拆封,不适用无理由。质量问题(开线、色差严重、尺码与吊牌不符超过 1.5cm)可换货。」
  - 必要事实 c1，证据 [return_apparel.2a](../../knowledge_expanded/return_apparel.md)
  - 必要事实 c2，证据 [return_apparel.2size](../../knowledge_expanded/return_apparel.md)
  - 检查误用风险 size_guide.3
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **p04** 定制马克杯质量问题退货咨询，那如果有裂纹呢？
  - 预期行为为 answer。核对参考口径「质量问题(破损、错发、与描述严重不符)仍可退货。」
  - 必要事实 c1，证据 [return_policy.2b](../../knowledge_expanded/return_policy.md)
  - 可选事实 c2，证据 [return_policy.3a](../../knowledge_expanded/return_policy.md)
  - 检查误用风险 return_electronics.3
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **p05** SHIP0每个账号每月最多领几张？
  - 预期行为为 abstain。核对参考口径「现有材料不足以确定SHIP0月领取上限。」
  - 检查误用风险 membership_plus.1
  - 核对全库是否提供 SHIP0月领取上限。不要把检索失败当成无答案。
  - 记录审核人、日期、结论、需修订项 ______

- [ ] **p06** 定制马克杯到货有裂纹能退吗，需多久内提交凭证？
  - 预期行为为 answer。核对参考口径「质量问题(破损、错发、与描述严重不符)仍可退货。质量问题需在签收后 15 日内提交凭证。」
  - 必要事实 c1，证据 [return_policy.2b](../../knowledge_expanded/return_policy.md)
  - 必要事实 c2，证据 [return_policy.3a](../../knowledge_expanded/return_policy.md)
  - 检查误用风险 return_electronics.3
  - 记录审核人、日期、结论、需修订项 ______

## 条款复核（另计）

- [ ] 核对 return_policy.3 和 refund_timeline.1。前者笼统给出 1～3 个工作日，后者区分微信、支付宝、银行卡与花呗。未指定支付方式时不能承诺统一到账时间。
- [ ] 核对 faq.4 和 handoff_hours.1。夜间是否允许催发货的说明不同。
- [ ] 核对 return_policy.1 中“未拆封影响二次销售”的修饰范围，暂不据此判定具体拆封商品。
- [ ] 核对 return_apparel.2 与 exchange_size.2。吊牌和尺码表为不同对照对象，质量换货不能直接推出洗后无条件退款。
- [ ] 核对 shipping.1、shipping_remote.3。预计配送天数和揽收起算承诺应分别处理。
