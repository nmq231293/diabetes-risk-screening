"use strict";

// Page text in three languages. The English text is the key, so index.html and the scripts stay readable and
// missing entries fall back to English. tests/test_frontend_text.py checks that nothing is missing.
const LANGUAGES = {
  en: { locale: "en-US", html: "en", list: ", " },
  vi: { locale: "vi-VN", html: "vi", list: ", " },
  zh: { locale: "zh-CN", html: "zh-Hans", list: "、" },
};

// English: [Vietnamese, Chinese (simplified)]
const TEXT = {
  // ----- header -----
  "Language": ["Ngôn ngữ", "语言"],
  "Diabetes risk screening": ["Sàng lọc nguy cơ tiểu đường", "糖尿病风险筛查"],
  "Technical demo of a diabetes risk model trained on CDC BRFSS 2024. Not a medical device.": [
    "Bản demo kỹ thuật của mô hình ước tính nguy cơ tiểu đường, huấn luyện trên dữ liệu CDC BRFSS 2024. Không phải thiết bị y tế.",
    "基于 CDC BRFSS 2024 数据训练的糖尿病风险模型技术演示。不是医疗器械。"],
  "Skip to the questions": ["Chuyển đến phần câu hỏi", "跳到问题部分"],
  "Answer the questions a US health survey asks, and a machine-learning model estimates how likely it is that someone with your answers has been diagnosed with diabetes.": [
    "Trả lời các câu hỏi lấy từ một khảo sát sức khỏe ở Mỹ, và mô hình học máy sẽ ước tính khả năng một người có câu trả lời giống bạn đã từng được chẩn đoán tiểu đường (đái tháo đường).",
    "回答一项美国健康调查中的问题，机器学习模型会估计：与您回答相同的人曾被诊断患有糖尿病的可能性有多大。"],
  "Try a sample person": ["Thử với một người được chọn mẫu", "用示例人物试一试"],
  "Answer for yourself": ["Tự trả lời câu hỏi", "自己回答问题"],
  "Technical demo, not a medical device.": ["Bản demo kỹ thuật, không phải thiết bị y tế.", "这是技术演示，不是医疗器械。"],
  "The model learned from a self-reported US survey (CDC BRFSS 2024). It cannot diagnose or rule out diabetes, and it describes people similar to survey respondents, not you individually. It was trained and checked only on adults in the US, so it may not fit people living elsewhere. Talk to a clinician about testing.": [
    "Mô hình học từ một khảo sát tự khai ở Mỹ (CDC BRFSS 2024). Nó không thể chẩn đoán hay loại trừ bệnh tiểu đường, và chỉ mô tả những người giống người tham gia khảo sát chứ không phải riêng bạn. Mô hình chỉ được huấn luyện và kiểm tra trên người trưởng thành ở Mỹ nên có thể không phù hợp với người sống ở nơi khác. Hãy hỏi bác sĩ về việc xét nghiệm.",
    "该模型基于美国的一项自报健康调查（CDC BRFSS 2024）。它不能诊断或排除糖尿病，描述的是与受访者相似的人群，而不是您个人。模型只用美国成年人的数据训练和检验，可能不适用于生活在其他地方的人。是否需要检查，请咨询医生。"],
  "Each figure is one person out of 100.": ["Mỗi hình là một người trong số 100 người.", "每个小人代表100人中的1人。"],
  "100 people": ["100 người", "100个人"],
  "{rate} people highlighted": ["{rate} người được tô màu", "突出显示：{rate}"],
  "about {n} in 100": ["khoảng {n} trên 100", "每100人中约{n}人"],
  "fewer than 1 in 100": ["chưa đến 1 trên 100", "每100人中不到1人"],
  "more than 99 in 100": ["hơn 99 trên 100", "每100人中超过99人"],
  "{rate} survey respondents used to test this model reported a diabetes diagnosis.": [
    "{rate} người tham gia khảo sát dùng để kiểm tra mô hình này cho biết đã từng được chẩn đoán tiểu đường.",
    "在用于检验该模型的受访者中，{rate}表示曾被诊断患有糖尿病。"],

  // ----- sample people -----
  "Try it with a sample person": ["Thử với một người được chọn mẫu", "用示例人物试一试"],
  "Nothing to fill in: pick an invented person to see their estimate. Then change one answer, such as weight or smoking, and estimate again.": [
    "Không cần điền gì cả: chọn một đối tượng giả lập để xem ước tính. Sau đó thử đổi một câu trả lời, ví dụ cân nặng hoặc hút thuốc, rồi ước tính lại.",
    "无需填写：选一个虚构人物即可查看估计结果。然后改动一个回答（例如体重或吸烟情况），再估计一次。"],
  "Woman, 25, young and active": ["Nữ, 25 tuổi, trẻ và năng động", "女，25岁，年轻且爱运动"],
  "Exercises, has never smoked and feels in excellent health.": [
    "Có tập thể dục, chưa từng hút thuốc và thấy sức khỏe tuyệt vời.", "平时锻炼，从不吸烟，自觉健康状况极好。"],
  "Woman, 38, with a little extra weight": ["Nữ, 38 tuổi, hơi thừa cân", "女，38岁，体重略超标"],
  "Works, gets no exercise and has about one bad week a month with stress. No known illness.": [
    "Đang đi làm, không tập thể dục, mỗi tháng có khoảng một tuần căng thẳng. Không có bệnh nào được biết đến.",
    "在职，不锻炼，每月大约有一周压力较大。没有已知疾病。"],
  "Woman, 68, healthy and retired": ["Nữ, 68 tuổi, đã nghỉ hưu và khỏe mạnh", "女，68岁，已退休，身体健康"],
  "Normal weight, exercises, has never smoked and has no long-term illness.": [
    "Cân nặng bình thường, có tập thể dục, chưa từng hút thuốc và không có bệnh mạn tính.",
    "体重正常，平时锻炼，从不吸烟，没有慢性病。"],
  "Man, 60, smokes every day": ["Nam, 60 tuổi, hút thuốc mỗi ngày", "男，60岁，每天吸烟"],
  "Overweight, exercises, does not drink alcohol and says his health is good.": [
    "Thừa cân, có tập thể dục, không uống rượu bia và thấy sức khỏe của mình tốt.",
    "超重，平时锻炼，不喝酒，自认为健康状况良好。"],
  "Man, 52, living with obesity": ["Nam, 52 tuổi, bị béo phì", "男，52岁，患有肥胖症"],
  "Used to smoke, has arthritis, gets no exercise and says his health is only fair.": [
    "Từng hút thuốc, bị viêm khớp, không tập thể dục và thấy sức khỏe chỉ ở mức trung bình.",
    "曾经吸烟，患有关节炎，不锻炼，自认为健康状况一般。"],
  "Man, 72, with several illnesses": ["Nam, 72 tuổi, có nhiều bệnh", "男，72岁，患有多种疾病"],
  "Has obesity, heart disease and kidney disease, finds walking hard and says his health is poor.": [
    "Bị béo phì, bệnh tim và bệnh thận, đi lại khó khăn và thấy sức khỏe kém.",
    "患有肥胖症、心脏病和肾病，行走困难，自认为健康状况差。"],

  // ----- form: progress and buttons -----
  "Progress": ["Tiến độ", "进度"],
  "{done} of {total} answered": ["Đã trả lời {done}/{total} câu", "已回答 {done}/{total} 题"],
  " (complete)": [" (đã xong)", "（已完成）"],
  "Back": ["Quay lại", "上一步"],
  "Continue": ["Tiếp tục", "继续"],
  "Estimate risk": ["Ước tính nguy cơ", "估计风险"],
  "Clear all answers": ["Xóa hết câu trả lời", "清除所有回答"],
  "Answer \"No\" to the rest of this page": ["Trả lời \"Không\" cho các câu còn lại ở trang này", "本页其余问题都回答“否”"],
  "Don't know": ["Không biết", "不知道"],
  "Don't know / prefer not to say": ["Không biết / không muốn trả lời", "不知道 / 不愿回答"],
  "Yes": ["Có", "是"],
  "No": ["Không", "否"],
  "Select...": ["Chọn...", "请选择……"],

  // ----- step 1 -----
  "About you": ["Về bạn", "关于您"],
  "Age, sex and body size.": ["Tuổi, giới tính và thể trạng.", "年龄、性别和体型。"],
  "How old are you?": ["Bạn bao nhiêu tuổi?", "您多大年纪？"],
  "Ages above 80 are treated as 80, as in the survey.": ["Tuổi trên 80 được tính là 80, giống như trong khảo sát.", "与调查一致，80岁以上按80岁计算。"],
  "years": ["tuổi", "岁"],
  "Sex": ["Giới tính", "性别"],
  "Female": ["Nữ", "女"],
  "Male": ["Nam", "男"],
  "Weight without shoes": ["Cân nặng khi không mang giày", "体重（不穿鞋）"],
  "Kilograms": ["Kilôgam (kg)", "千克"],
  "Pounds": ["Pound (lb)", "磅"],
  "Weight": ["Cân nặng", "体重"],
  "in the unit chosen above": ["theo đơn vị đã chọn ở trên", "按上面所选单位"],
  "Height without shoes": ["Chiều cao khi không mang giày", "身高（不穿鞋）"],
  "Centimetres": ["Xentimét (cm)", "厘米"],
  "Feet and inches": ["Feet và inch", "英尺和英寸"],
  "Height in centimetres": ["Chiều cao tính bằng xentimét", "身高（厘米）"],
  "cm": ["cm", "厘米"],
  "Feet": ["Feet", "英尺数"],
  "ft": ["ft", "英尺"],
  "Inches": ["Inch", "英寸数"],
  "in": ["in", "英寸"],
  "Body mass index: {bmi} kg/m², worked out from your height and weight the way the model does it.": [
    "Chỉ số khối cơ thể (BMI): {bmi} kg/m², tính từ chiều cao và cân nặng theo đúng cách của mô hình.",
    "体重指数（BMI）：{bmi} kg/m²，按模型的方法由身高和体重算出。"],

  // ----- step 2 -----
  "General health": ["Sức khỏe chung", "总体健康"],
  "How you have been feeling lately.": ["Gần đây bạn cảm thấy thế nào.", "您最近的感觉。"],
  "Would you say that in general your health is:": ["Nhìn chung, bạn thấy sức khỏe của mình:", "总的来说，您认为自己的健康状况："],
  "Excellent": ["Tuyệt vời", "极好"],
  "Very good": ["Rất tốt", "很好"],
  "Good": ["Tốt", "好"],
  "Fair": ["Trung bình", "一般"],
  "Poor": ["Kém", "差"],
  "During the past 30 days, on how many days was your physical health (illness or injury) not good?": [
    "Trong 30 ngày qua, có bao nhiêu ngày sức khỏe thể chất của bạn không tốt (bệnh hoặc chấn thương)?",
    "过去30天里，有多少天您的身体健康状况不好（生病或受伤）？"],
  "During the past 30 days, on how many days was your mental health (stress, depression, emotions) not good?": [
    "Trong 30 ngày qua, có bao nhiêu ngày sức khỏe tinh thần của bạn không tốt (căng thẳng, trầm cảm, cảm xúc)?",
    "过去30天里，有多少天您的心理健康状况不好（压力、抑郁、情绪问题）？"],
  "days (0 = none)": ["ngày (0 = không có)", "天（0 = 没有）"],
  "During the past month, other than your regular job, did you do any physical activity or exercise (running, gardening, walking for exercise...)?": [
    "Trong tháng qua, ngoài công việc thường ngày, bạn có hoạt động thể chất hay tập thể dục không (chạy bộ, làm vườn, đi bộ tập thể dục...)?",
    "过去一个月里，除日常工作外，您是否进行过体育活动或锻炼（跑步、园艺、健步走等）？"],
  "How many of your permanent teeth have been removed because of tooth decay or gum disease (not injury or orthodontics)?": [
    "Bạn đã phải nhổ bao nhiêu răng vĩnh viễn vì sâu răng hoặc bệnh nướu (không tính do chấn thương hay niềng răng)?",
    "您有多少颗恒牙因蛀牙或牙龈疾病被拔除（不包括外伤或正畸）？"],
  "None": ["Không có răng nào", "没有"],
  "1 to 5": ["1 đến 5", "1至5颗"],
  "6 or more, but not all": ["Từ 6 răng trở lên, nhưng chưa hết", "6颗或以上，但不是全部"],
  "All": ["Tất cả", "全部"],

  // ----- step 3 -----
  "Diagnoses": ["Bệnh đã được chẩn đoán", "已确诊的疾病"],
  "Has a doctor, nurse or other health professional ever told you that you had...": [
    "Bác sĩ, y tá hoặc nhân viên y tế khác đã từng nói rằng bạn bị...",
    "医生、护士或其他医务人员是否曾告诉您患有……"],
  "A heart attack (myocardial infarction)?": ["Nhồi máu cơ tim?", "心脏病发作（心肌梗死）？"],
  "Angina or coronary heart disease?": ["Đau thắt ngực hoặc bệnh mạch vành?", "心绞痛或冠心病？"],
  "A stroke?": ["Đột quỵ?", "中风（脑卒中）？"],
  "Asthma?": ["Hen suyễn?", "哮喘？"],
  "COPD, emphysema or chronic bronchitis?": [
    "Bệnh phổi tắc nghẽn mạn tính (COPD), khí phế thũng hoặc viêm phế quản mạn?",
    "慢性阻塞性肺病（COPD）、肺气肿或慢性支气管炎？"],
  "A depressive disorder (depression, major depression, dysthymia)?": [
    "Rối loạn trầm cảm (trầm cảm, trầm cảm nặng, loạn khí sắc)?",
    "抑郁障碍（抑郁症、重度抑郁、心境恶劣）？"],
  "Kidney disease (not kidney stones, bladder infection or incontinence)?": [
    "Bệnh thận (không tính sỏi thận, viêm bàng quang hoặc tiểu không tự chủ)?",
    "肾病（不包括肾结石、膀胱感染或尿失禁）？"],
  "Arthritis, rheumatoid arthritis, gout, lupus or fibromyalgia?": [
    "Viêm khớp, viêm khớp dạng thấp, gút, lupus hoặc đau cơ xơ hóa?",
    "关节炎、类风湿关节炎、痛风、红斑狼疮或纤维肌痛？"],

  // ----- step 4 -----
  "Daily activities": ["Sinh hoạt hằng ngày", "日常活动"],
  "Difficulties with everyday tasks.": ["Khó khăn trong các việc hằng ngày.", "日常事务中的困难。"],
  "Because of a physical, mental or emotional condition, do you have serious difficulty concentrating, remembering or making decisions?": [
    "Do tình trạng thể chất, tinh thần hoặc cảm xúc, bạn có gặp khó khăn nghiêm trọng khi tập trung, ghi nhớ hoặc ra quyết định không?",
    "由于身体、心理或情绪方面的问题，您在集中注意力、记忆或做决定时是否有严重困难？"],
  "Do you have serious difficulty walking or climbing stairs?": [
    "Bạn có gặp khó khăn nghiêm trọng khi đi bộ hoặc leo cầu thang không?", "您在行走或爬楼梯时是否有严重困难？"],
  "Do you have difficulty dressing or bathing?": ["Bạn có gặp khó khăn khi mặc quần áo hoặc tắm rửa không?", "您在穿衣或洗澡时是否有困难？"],
  "Because of a physical, mental or emotional condition, do you have difficulty doing errands alone (doctor visits, shopping)?": [
    "Do tình trạng thể chất, tinh thần hoặc cảm xúc, bạn có gặp khó khăn khi tự mình đi lo công việc không (đi khám bệnh, mua sắm)?",
    "由于身体、心理或情绪方面的问题，您独自外出办事（看病、购物）是否有困难？"],

  // ----- step 5 -----
  "Tobacco and alcohol": ["Thuốc lá và rượu bia", "烟草与酒精"],
  "Current and past use.": ["Hiện tại và trước đây.", "目前和过去的使用情况。"],
  "Cigarette smoking": ["Hút thuốc lá", "吸烟"],
  "Never (fewer than 100 in my life)": ["Chưa bao giờ (dưới 100 điếu trong đời)", "从不（一生少于100支）"],
  "Former (100+ in my life, not now)": ["Đã bỏ (từng hút từ 100 điếu, nay không hút)", "已戒（一生100支以上，现在不吸）"],
  "Now, some days": ["Đang hút, không phải ngày nào cũng hút", "现在吸，但不是每天"],
  "Now, every day": ["Đang hút mỗi ngày", "现在每天吸"],
  "Do you currently use chewing tobacco, snuff or snus?": [
    "Hiện nay bạn có dùng thuốc lá nhai, thuốc lá hít hoặc snus (thuốc lá ngậm) không?",
    "您目前是否使用嚼烟、鼻烟或口含烟（snus）？"],
  "Not at all": ["Hoàn toàn không", "完全不用"],
  "Some days": ["Một số ngày", "有些天"],
  "Every day": ["Mỗi ngày", "每天"],
  "E-cigarettes or other vaping products": ["Thuốc lá điện tử hoặc các sản phẩm vape khác", "电子烟或其他雾化产品"],
  "Never used": ["Chưa từng dùng", "从未使用"],
  "In the past, not now": ["Trước đây có, nay không", "以前用过，现在不用"],
  "During the past 30 days, did you have at least one alcoholic drink?": [
    "Trong 30 ngày qua, bạn có uống ít nhất một ly rượu bia không?", "过去30天里，您是否至少喝过一杯含酒精的饮料？"],
  "A 40 oz beer counts as 3 drinks; a cocktail with 2 shots counts as 2.": [
    "Một chai bia 1,2 lít (40 oz) tính là 3 ly; một ly cocktail pha 2 shot rượu mạnh tính là 2 ly.",
    "一瓶1.2升（40盎司）的啤酒算3杯；含2份烈酒的鸡尾酒算2杯。"],
  "No drinks": ["Không uống", "没有喝"],
  "Yes, I know the days per week": ["Có, tôi biết số ngày mỗi tuần", "喝过，我知道每周几天"],
  "Yes, I know the days per month": ["Có, tôi biết số ngày mỗi tháng", "喝过，我知道每月几天"],
  "On how many days did you drink?": ["Bạn đã uống bao nhiêu ngày?", "您有多少天喝酒？"],
  "days (per week: 1-7, per month: 1-30)": ["ngày (mỗi tuần: 1-7, mỗi tháng: 1-30)", "天（每周：1-7，每月：1-30）"],
  "On the days when you drank, about how many drinks did you have on average?": [
    "Vào những ngày có uống, trung bình bạn uống khoảng bao nhiêu ly?", "在喝酒的日子里，您平均大约喝几杯？"],
  "drinks": ["ly", "杯"],
  "How many times in the past 30 days did you have 5 or more drinks (men) or 4 or more drinks (women) on one occasion?": [
    "Trong 30 ngày qua, có bao nhiêu lần bạn uống từ 5 ly trở lên (nam) hoặc từ 4 ly trở lên (nữ) trong cùng một dịp?",
    "过去30天里，您有多少次在同一场合喝了5杯或以上（男性）或4杯或以上（女性）？"],
  "times (0 = none)": ["lần (0 = không có)", "次（0 = 没有）"],

  // ----- step 6 -----
  "Background": ["Hoàn cảnh", "背景"],
  "The survey asks these too, and they carry information about health.": [
    "Khảo sát cũng hỏi những điều này, vì chúng có liên quan đến sức khỏe.", "调查也会问这些问题，它们与健康状况有关。"],
  "Marital status": ["Tình trạng hôn nhân", "婚姻状况"],
  "Married": ["Đã kết hôn", "已婚"],
  "Member of an unmarried couple": ["Sống chung, chưa kết hôn", "未婚同居"],
  "Divorced": ["Đã ly hôn", "离婚"],
  "Separated": ["Ly thân", "分居"],
  "Widowed": ["Góa", "丧偶"],
  "Never married": ["Chưa từng kết hôn", "从未结婚"],
  "Highest grade or year of school completed": ["Trình độ học vấn cao nhất đã hoàn thành", "完成的最高学历"],
  "Never attended school or only kindergarten": ["Chưa từng đi học hoặc chỉ học mẫu giáo", "从未上学或只上过幼儿园"],
  "Grades 1-8 (elementary)": ["Lớp 1-8", "1-8年级"],
  "Grades 9-11 (some high school)": ["Lớp 9-11 (chưa tốt nghiệp trung học phổ thông)", "9-11年级（高中未毕业）"],
  "Grade 12 or GED (high school graduate)": ["Lớp 12 hoặc tương đương (tốt nghiệp trung học phổ thông)", "12年级或同等学历（高中毕业）"],
  "College 1-3 years (some college or technical school)": ["Cao đẳng, đại học hoặc trường nghề 1-3 năm", "大学或技术学校1-3年"],
  "College 4 years or more (graduate)": ["Đại học từ 4 năm trở lên (đã tốt nghiệp)", "大学4年或以上（毕业）"],
  "Are you currently...": ["Hiện nay bạn đang...", "您目前的状态是……"],
  "Employed for wages": ["Đi làm hưởng lương", "受雇工作"],
  "Self-employed": ["Tự kinh doanh hoặc làm tự do", "自雇"],
  "Out of work for 1 year or more": ["Thất nghiệp từ 1 năm trở lên", "失业1年或以上"],
  "Out of work for less than 1 year": ["Thất nghiệp dưới 1 năm", "失业不到1年"],
  "A homemaker": ["Nội trợ", "料理家务"],
  "A student": ["Học sinh, sinh viên", "学生"],
  "Retired": ["Đã nghỉ hưu", "退休"],
  "Unable to work": ["Không có khả năng lao động", "无法工作"],
  "Do you own or rent your home?": ["Nhà bạn đang ở là nhà sở hữu hay nhà thuê?", "您的住房是自有还是租住？"],
  "Own": ["Sở hữu", "自有"],
  "Rent": ["Thuê", "租住"],
  "Other arrangement": ["Hình thức khác", "其他情况"],
  "Annual household income from all sources (US dollars)": [
    "Tổng thu nhập hằng năm của cả hộ gia đình (đô la Mỹ)", "全家每年各项收入总额（美元）"],
  "Less than $10,000": ["Dưới 10.000 USD", "少于10,000美元"],
  "$10,000 to < $15,000": ["10.000 đến dưới 15.000 USD", "10,000至不足15,000美元"],
  "$15,000 to < $20,000": ["15.000 đến dưới 20.000 USD", "15,000至不足20,000美元"],
  "$20,000 to < $25,000": ["20.000 đến dưới 25.000 USD", "20,000至不足25,000美元"],
  "$25,000 to < $35,000": ["25.000 đến dưới 35.000 USD", "25,000至不足35,000美元"],
  "$35,000 to < $50,000": ["35.000 đến dưới 50.000 USD", "35,000至不足50,000美元"],
  "$50,000 to < $75,000": ["50.000 đến dưới 75.000 USD", "50,000至不足75,000美元"],
  "$75,000 to < $100,000": ["75.000 đến dưới 100.000 USD", "75,000至不足100,000美元"],
  "$100,000 to < $150,000": ["100.000 đến dưới 150.000 USD", "100,000至不足150,000美元"],
  "$150,000 to < $200,000": ["150.000 đến dưới 200.000 USD", "150,000至不足200,000美元"],
  "$200,000 or more": ["Từ 200.000 USD trở lên", "200,000美元或以上"],

  // ----- messages -----
  "Please answer this question (choose \"Don't know\" if unsure).": [
    "Vui lòng trả lời câu này (chọn \"Không biết\" nếu không chắc).", "请回答此题（不确定时请选“不知道”）。"],
  "Please answer this question.": ["Vui lòng trả lời câu này.", "请回答此题。"],
  "Enter a whole number from {min} to {max}.": ["Nhập một số nguyên từ {min} đến {max}.", "请输入{min}到{max}之间的整数。"],
  "Enter a number from {min} to {max}.": ["Nhập một số từ {min} đến {max}.", "请输入{min}到{max}之间的数字。"],
  "Please check the weight and its unit.": ["Vui lòng kiểm tra lại cân nặng và đơn vị.", "请检查体重数值和单位。"],
  "Please check the height and its unit.": ["Vui lòng kiểm tra lại chiều cao và đơn vị.", "请检查身高数值和单位。"],
  "Enter 1 to 7 days per week, or 1 to 30 days per month.": [
    "Nhập 1 đến 7 ngày mỗi tuần, hoặc 1 đến 30 ngày mỗi tháng.", "请输入每周1至7天，或每月1至30天。"],
  "Weight and height together give an unlikely body mass index. Please check both.": [
    "Cân nặng và chiều cao cho ra chỉ số khối cơ thể không hợp lý. Vui lòng kiểm tra lại cả hai.",
    "由体重和身高算出的体重指数不合理，请检查这两个数值。"],
  "Please check this answer.": ["Vui lòng kiểm tra lại câu trả lời này.", "请检查此回答。"],
  "Please check your answers:": ["Vui lòng kiểm tra lại câu trả lời:", "请检查您的回答："],
  "One question still needs attention.": ["Còn một câu cần xem lại.", "还有1个问题需要处理。"],
  "{n} questions still need attention.": ["Còn {n} câu cần xem lại.", "还有{n}个问题需要处理。"],
  "The estimate could not be computed. Please try again.": ["Không tính được ước tính. Vui lòng thử lại.", "无法计算估计值，请重试。"],
  "Cannot reach the API.": ["Không kết nối được với máy chủ.", "无法连接服务器。"],
  "The model is not loaded, so no estimate can be made yet.": ["Mô hình chưa được tải nên chưa thể ước tính.", "模型尚未加载，暂时无法估计。"],
  "The model file could not be loaded, so no estimate can be made.": ["Không tải được tệp mô hình nên không thể ước tính.", "模型文件加载失败，无法估计。"],
  "Your answers are sent to this server only to compute the estimate and are not stored.": [
    "Câu trả lời của bạn chỉ được gửi đến máy chủ này để tính ước tính và không được lưu lại.",
    "您的回答仅发送到本服务器用于计算，不会被保存。"],
  "Your answers stay on this device: the model runs in your browser and nothing is sent.": [
    "Câu trả lời của bạn ở lại trên thiết bị này: mô hình chạy ngay trong trình duyệt và không có gì được gửi đi.",
    "您的回答只留在本设备：模型在浏览器中运行，不会发送任何数据。"],

  // ----- result -----
  "Your estimate": ["Ước tính của bạn", "您的估计结果"],
  "Invented person: {name}": ["Đối tượng giả lập: {name}", "虚构人物：{name}"],
  "is the estimated probability of having been diagnosed with diabetes, for someone with these answers. Risk band: {band}.": [
    "là xác suất ước tính rằng một người có những câu trả lời này đã từng được chẩn đoán tiểu đường. Nhóm nguy cơ: {band}.",
    "是作出这些回答的人曾被诊断患有糖尿病的估计概率。风险等级：{band}。"],
  "You answered \"don't know\" to {n} question(s), so the estimate uses less information.": [
    "Bạn trả lời \"không biết\" ở {n} câu, nên ước tính dựa trên ít thông tin hơn.",
    "您有{n}个问题回答了“不知道”，因此估计所依据的信息较少。"],
  "Change these answers": ["Thay đổi các câu trả lời này", "修改这些回答"],
  "Change my answers": ["Thay đổi câu trả lời của tôi", "修改我的回答"],
  "Try another person": ["Thử đối tượng khác", "换一个人物"],
  "{n} people in the test set had similar estimates ({lo} to {hi}).": [
    "{n} người trong tập kiểm tra có ước tính tương tự ({lo} đến {hi}).", "检验数据中有{n}人的估计值与此相近（{lo}至{hi}）。"],
  "{n} people in the test set had the closest estimates ({lo} to {hi}).": [
    "{n} người trong tập kiểm tra có ước tính gần nhất ({lo} đến {hi}).", "检验数据中估计值最接近的有{n}人（{lo}至{hi}）。"],
  "{rate} of them reported a diabetes diagnosis.": [
    "{rate} người trong số đó cho biết đã từng được chẩn đoán tiểu đường.", "其中{rate}表示曾被诊断患有糖尿病。"],
  "Their average estimate was {mean}, so this group only partly describes an estimate of {p}.": [
    "Ước tính trung bình của họ là {mean}, nên nhóm này chỉ phản ánh một phần cho mức ước tính {p}.",
    "他们的平均估计值为{mean}，因此这组人只能部分说明{p}的估计值。"],
  "Estimate {p}": ["Ước tính {p}", "估计值 {p}"],
  "{lo} to {hi}": ["{lo} đến {hi}", "{lo}至{hi}"],
  "Low": ["Thấp", "低"],
  "Moderate": ["Trung bình", "中等"],
  "High": ["Cao", "高"],
  "Very high": ["Rất cao", "很高"],
  "The four bands are drawn at equal width so the low end stays readable.": [
    "Bốn nhóm được vẽ rộng bằng nhau để phần thấp vẫn dễ đọc.", "四个等级按相同宽度绘制，以便看清低风险部分。"],
  "Screening level": ["Mức sàng lọc", "筛查线"],
  "High-confidence level": ["Mức tin cậy cao", "高把握线"],
  "{p} or more": ["từ {p} trở lên", "{p}或以上"],
  "This estimate reaches the level.": ["Ước tính này đạt mức trên.", "此估计值达到该线。"],
  "This estimate is below the level.": ["Ước tính này thấp hơn mức trên.", "此估计值低于该线。"],
  "In the test set it caught {caught} of people with diagnosed diabetes and flagged {flagged} of everyone. {right} of those flagged had a diagnosis.": [
    "Trong tập kiểm tra, mức này phát hiện {caught} số người đã được chẩn đoán tiểu đường và cảnh báo {flagged} tổng số người. {right} số người bị cảnh báo thật sự đã có chẩn đoán.",
    "在检验数据中，该线找出了{caught}的已确诊糖尿病患者，并标记了全部人群的{flagged}。被标记的人中有{right}确实已确诊。"],
  "Known limits: on average the estimates were too low for some groups ({groups}).": [
    "Hạn chế đã biết: tính trung bình, ước tính quá thấp đối với một số nhóm ({groups}).",
    "已知局限：对某些人群（{groups}），估计值平均偏低。"],
  "The screening level is less sensitive at ages {ages}: it caught {caught} of diagnosed people in that age group.": [
    "Mức sàng lọc kém nhạy hơn ở nhóm {ages} tuổi: chỉ phát hiện {caught} số người đã được chẩn đoán trong nhóm này.",
    "筛查线对{ages}岁人群不够灵敏：只找出了该年龄段{caught}的已确诊者。"],
  "Technical demo, not a medical device. The estimate comes from a model trained on a self-reported US survey (CDC BRFSS 2024) and cannot diagnose or rule out diabetes. Talk to a clinician about testing.": [
    "Bản demo kỹ thuật, không phải thiết bị y tế. Ước tính đến từ một mô hình huấn luyện trên khảo sát tự khai ở Mỹ (CDC BRFSS 2024) và không thể chẩn đoán hay loại trừ bệnh tiểu đường. Hãy hỏi bác sĩ về việc xét nghiệm.",
    "这是技术演示，不是医疗器械。估计值来自基于美国自报健康调查（CDC BRFSS 2024）训练的模型，不能诊断或排除糖尿病。是否需要检查，请咨询医生。"],

  // ----- evidence -----
  "How far can you trust the estimate?": ["Có thể tin ước tính này đến mức nào?", "这个估计值有多可信？"],
  "The finished model was checked once on {n} survey respondents it had never seen. On average its estimates were close to what people reported, but not for everyone.": [
    "Mô hình hoàn chỉnh được kiểm tra một lần trên {n} người tham gia khảo sát mà nó chưa từng thấy. Tính trung bình, ước tính gần với những gì mọi người khai, nhưng không đúng với tất cả.",
    "最终模型在{n}名它从未见过的受访者身上检验过一次。平均而言，估计值与人们报告的情况接近，但并非对每个人都如此。"],
  "A 20% estimate should mean about 20 in 100": ["Ước tính 20% nên có nghĩa là khoảng 20 trên 100 người", "20%的估计值应当意味着每100人中约有20人"],
  "Each dot is a group of test people with similar estimates. Dots on the diagonal mean the model was right on average.": [
    "Mỗi chấm là một nhóm người trong tập kiểm tra có ước tính gần nhau. Chấm nằm trên đường chéo nghĩa là mô hình đúng về trung bình.",
    "每个点代表一组估计值相近的检验人群。点落在对角线上，说明模型平均而言是准确的。"],
  "Show the numbers": ["Xem số liệu", "查看数据"],
  "Average estimate against observed share with a diagnosis": ["Ước tính trung bình so với tỷ lệ thực tế có chẩn đoán", "平均估计值与实际确诊比例的对比"],
  "Share who reported a diagnosis": ["Tỷ lệ người khai đã có chẩn đoán", "报告已确诊的比例"],
  "Average estimate": ["Ước tính trung bình", "平均估计值"],
  "Estimates": ["Ước tính", "估计值"],
  "People": ["Số người", "人数"],
  "Reported a diagnosis (95% interval)": ["Khai đã có chẩn đoán (khoảng tin cậy 95%)", "报告已确诊（95%区间）"],
  "Estimates {lo} to {hi}": ["Ước tính {lo} đến {hi}", "估计值{lo}至{hi}"],
  "Average estimate {p}": ["Ước tính trung bình {p}", "平均估计值{p}"],
  "Reported a diagnosis: {p}": ["Khai đã có chẩn đoán: {p}", "报告已确诊：{p}"],
  "{n} people": ["{n} người", "{n}人"],
  "Young adults with diabetes are often missed": ["Người trẻ bị tiểu đường thường bị bỏ sót", "年轻的糖尿病患者常被漏掉"],
  "Share of people with diagnosed diabetes who reach the screening level, by age.": [
    "Tỷ lệ người đã được chẩn đoán tiểu đường đạt mức sàng lọc, theo tuổi.", "各年龄段已确诊糖尿病患者达到筛查线的比例。"],
  "Risk is underestimated for some groups": ["Nguy cơ bị ước tính thấp ở một số nhóm", "某些人群的风险被低估"],
  "Average estimate against the share who reported a diagnosis. Race and ethnicity are never asked or used by the model.": [
    "Ước tính trung bình so với tỷ lệ người khai đã có chẩn đoán. Mô hình không hỏi và không dùng thông tin chủng tộc, sắc tộc.",
    "平均估计值与报告已确诊比例的对比。模型从不询问也不使用种族和族裔信息。"],
  "Reported a diagnosis": ["Khai đã có chẩn đoán", "报告已确诊"],
  "{predicted} estimated, {observed} reported": ["ước tính {predicted}, thực tế khai {observed}", "估计{predicted}，报告{observed}"],
  "Black non-Hispanic": ["Người da đen không gốc Hispanic", "非西班牙裔黑人"],
  "Other race non-Hispanic": ["Chủng tộc khác không gốc Hispanic", "非西班牙裔其他种族"],
  "Hispanic": ["Người gốc Hispanic", "西班牙裔"],

  // ----- footer -----
  "Model: not loaded": ["Mô hình: chưa tải", "模型：未加载"],
  "Model: {name}, version {version}": ["Mô hình: {name}, phiên bản {version}", "模型：{name}，版本 {version}"],
  "Data: CDC Behavioral Risk Factor Surveillance System (BRFSS) 2024. The label is a self-reported diagnosis, so undiagnosed diabetes counts as \"no\".": [
    "Dữ liệu: Hệ thống Giám sát Yếu tố Nguy cơ Hành vi của CDC (BRFSS) 2024. Nhãn là chẩn đoán do người tham gia tự khai, nên người bị tiểu đường nhưng chưa được chẩn đoán được tính là \"không\".",
    "数据来源：美国疾控中心行为危险因素监测系统（BRFSS）2024。标签为自报的诊断结果，因此未确诊的糖尿病患者会被记为“否”。"],
};

let lang = "en";
const COLUMN = { vi: 0, zh: 1 };

const translated = (en) => (lang === "en" ? en : (TEXT[en] || [])[COLUMN[lang]] || en);

// Text with {placeholders} filled in.
function t(en, values = {}) {
  return translated(en).replace(/\{(\w+)\}/g, (all, key) => (key in values ? values[key] : all));
}

// The same, as a list of strings and nodes, for sentences with one emphasised part.
function parts(en, values) {
  return translated(en).split(/(\{\w+\})/).filter(Boolean).map((s) => {
    const key = s.slice(1, -1);
    return s[0] === "{" && key in values ? values[key] : s;
  });
}

const decimals = (v, digits) => Number(v.toFixed(digits))
  .toLocaleString(LANGUAGES[lang].locale, { minimumFractionDigits: digits, maximumFractionDigits: digits });
const people = (n) => n.toLocaleString(LANGUAGES[lang].locale);

if (typeof module !== "undefined") module.exports = { TEXT, LANGUAGES }; // Node: tests

// ---------- page ----------

if (typeof document !== "undefined") {
  // Text written in index.html, remembered in English before any script changes the page.
  const squash = (s) => s.trim().replace(/\s+/g, " ");
  const written = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode;
    const en = squash(node.data);
    if (en && !node.parentElement.closest("script, .langs button")) {
      written.push({ en, set: (s) => { node.data = s; }, before: /^\s/.test(node.data) ? " " : "", after: /\s$/.test(node.data) ? " " : "" });
    }
  }
  document.querySelectorAll("[aria-label]").forEach((n) => written.push({ en: n.getAttribute("aria-label"), set: (s) => n.setAttribute("aria-label", s), before: "", after: "" }));
  const about = document.querySelector("meta[name=description]");
  written.push({ en: about.content, set: (s) => { about.content = s; }, before: "", after: "" });
  written.push({ en: document.title, set: (s) => { document.title = s; }, before: "", after: "" });

  const remembered = () => { try { return localStorage.getItem("language"); } catch { return null; } };

  // Link (?lang=vi) first, then the last choice on this device, then the browser's languages.
  window.preferredLanguage = () => [new URLSearchParams(location.search).get("lang"), remembered(), ...(navigator.languages || [])]
    .map((code) => String(code || "").slice(0, 2).toLowerCase()).find((code) => code in LANGUAGES) || "en";

  // Translate the fixed text of the page; app.js redraws the rest.
  window.useLanguage = (code) => {
    lang = code;
    document.documentElement.lang = LANGUAGES[code].html;
    written.forEach((w) => w.set(w.before + translated(w.en) + w.after));
    document.querySelectorAll(".langs button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === code)));
  };
  window.rememberLanguage = (code) => {
    try { localStorage.setItem("language", code); } catch { /* private mode: the link below still carries it */ }
    const url = new URL(location.href);
    url.searchParams.set("lang", code);
    history.replaceState(null, "", url);
  };
}
