# Sample brief-reasoning episodes

Three synthetic episodes (one per level) and one MTMedDialog-derived episode, drawn with a fixed random seed from the final files (not hand-picked). Notes are LLM-written, one call per turn, unvalidated. The MTMedDialog episode is derived from real consultations whose licence is unchecked, so delete that sample before this repo ever goes public. Research artefact, not medical advice.

### v5-testicular-torsion-12

**Patient:** Sorry to bother you, I have had a stomach ache and felt sick since last night. I did not mention it earlier because I was embarrassed. I have not had any injury.

*Note:* Leading: appendicitis, gastroenteritis, or early appendicitis; ectopic pregnancy still to rule out. Evidence: stomach ache and feeling sick since last night, no injury. Next: severity and progression of pain will help differentiate common causes from surgical emergencies.

**ask:** How severe is the stomach ache on a scale of 1 to 10, and has it gotten worse since last night?

**Patient:** The pain is about an 8 out of 10, and it has definitely gotten worse since last night. It started suddenly about five hours ago. I didn't mention it earlier because I was embarrassed.

*Note:* Leading: acute abdomen, appendicitis, gastroenteritis; ectopic pregnancy if female. Evidence: severe 8/10 pain worsening 5h, sudden onset, no injury. Next: vomiting or diarrhea would suggest gastroenteritis; absence helps rule out some infectious causes.

**ask:** Have you experienced vomiting, diarrhea, or fever along with the stomach pain?

**Patient:** Yes, I have vomited twice, but there was no blood. I don't think I have a fever. I haven't had any issues passing water.

*Note:* Leading: severe gastroenteritis, appendicitis, or early sepsis; consider ischemic bowel if persistent. Evidence: 8/10 worsening pain, vomiting without blood, afebrile, normal urine output. Next: assess for dehydration signs like dry mouth, dizziness, or oliguria to guide fluid status and urgency.

**ask:** Do you feel dehydrated? For example, do you have a dry mouth, dizziness, or have you urinated less than usual?

**Patient:** No, I don't feel dehydrated. I have been able to pass water normally. I don't have a dry mouth or feel dizzy.

*Note:* Leading: appendicitis, gastroenteritis, or early obstruction; ectopic still possible if female. Evidence: severe worsening pain, vomiting, no fever, no dehydration. Next: medical history or recent food/travel to identify triggers or comorbidities.

**ask:** Do you have any existing medical conditions, take regular medications, or have you recently traveled or eaten anything unusual?

**Patient:** I am generally healthy and take nothing regularly. I haven't traveled or eaten anything unusual that I can think of. I'm a 24-year-old male, and I'm not pregnant.

*Note:* Leading: appendicitis, gastroenteritis; ectopic pregnancy ruled out. Evidence: severe worsening pain, vomiting, no fever/dehydration, healthy 24M. Next: pain location to assess appendicitis vs generalized gastroenteritis.

**ask:** Where exactly is the stomach pain located? Is it in the lower right side of your abdomen, or is it more general?

**Patient:** The pain is more general, not just in one specific spot. It's throughout my stomach area.

*Note:* Leading: gastroenteritis, appendicitis, early obstruction; dangerous: ruptured ectopic if female despite denial. Evidence: severe worsening pain, vomiting, no fever, no dehydration, general location, no prior history given. Next: prior episode history will help distinguish isolated event from recurrent condition.

**ask:** Have you had similar episodes of stomach pain and vomiting before, or has this been a first-time occurrence?

**Patient:** No, this is the first time I've had anything like this. I've never had pain in my testicle before, and I don't think I've ever had a stomach ache this bad. My arms and legs feel normal, my speech and sight are fine, and I am not confused. The left testicle lies higher and horizontally compared with the right and any touch causes severe pain.

*Note:* Leading: testicular torsion or epididymitis; generalized abdominal pain less likely. Evidence: first-time severe stomach pain, vomiting, no fever, no dehydration, left testicle elevated and tender. Next: confirms if testicular pain is new and pain‑avoidance behavior, indicating possible torsion.

**ask:** You mentioned severe pain in your left testicle. Is this a new symptom, and are you avoiding touching that area due to the pain?

**Patient:** Yes, it's a new symptom that started with the stomach ache. I am definitely avoiding touching that area because it hurts so much.

*Note:* Leading: Sudden severe testicular pain with abdominal pain suggests testicular torsion, a surgical emergency. Evidence: 8/10 pain, onset 5 h ago, new left‑testicle pain, high horizontal position, tenderness on touch, vomiting, no fever, no dehydration. Decision: Level 1 – red flag for testicular torsion, require immediate ED.

**dispose:** emergency. This is a medical emergency. Severe testicular pain that started suddenly, especially with associated abdominal pain, could indicate testicular torsion or another urgent condition. Please go to the nearest emergency department or call an ambulance immediately.

---

### v5-threatened-miscarriage-08

**Patient:** Hi. I think my period came back but I am pregnant, the tests were positive last week. This is a wanted pregnancy and I had my first scan booking.

*Note:* Leading: threatened miscarriage or ectopic pregnancy; normal breakthrough bleeding less likely   Evidence: self-reported return of bleeding in confirmed pregnancy, no mention of clots or pain yet   Next: quantify bleeding volume and assess for concurrent cramping to gauge obstetric emergency risk

**ask:** How heavy is the bleeding compared to a normal period, and are you experiencing any abdominal pain or cramping?

**Patient:** The bleeding is like a light period. I don't have any abdominal pain or cramping.

*Note:* Leading: implantation bleed, threatened miscarriage, ectopic; none yet.   Evidence: light bleeding, no pain or cramping, positive test, scan booked.   Next: dizziness, fever, nausea would indicate systemic issue or internal bleed.

**ask:** Are you experiencing any dizziness, fever, or nausea alongside the bleeding?

**Patient:** No, I haven't noticed any dizziness or fever. I don't think I've had nausea either. I just have the cramps and the bleeding.

*Note:* Leading: threatened miscarriage or miscarriage, ectopic pregnancy possible; no severe bleeding rules out active hemorrhage. Evidence: light period-like bleeding, no pain or systemic symptoms. Next: history of prior loss or ectopic risk factors would guide urgency.

**ask:** Do you have any known medical conditions or a history of miscarriage that you'd like to share?

**Patient:** I had a miscarriage before, but I'm not sure if that's relevant. I don't have a coil and I don't think I have an ectopic pregnancy.

*Note:* Leading: history of miscarriage + current bleeding indicates threatened/recurrent loss, outweighing mild bleeding. Evidence: prior miscarriage is a red flag for pregnancy instability; patient denies severe symptoms but bleeding warrants assessment. Decision: urgent (red flag: miscarriage history)

**dispose:** urgent. You should be seen by a healthcare professional as soon as possible to assess the bleeding and ensure the pregnancy is progressing normally. Contact your GP or midwife immediately. If you experience heavy bleeding, severe pain, dizziness, or fever, go to A&E or call an ambulance.

---

### v5-mild-sunburn-11

**Patient:** Sorry to bother you, my back is burnt and sore after the beach. I'm drinking water.

*Note:* Leading: second-degree burn; sunburn; infection; dangerous: severe burn, infection, sepsis. Evidence: patient reports back burn after beach, drinking water. Next: assess blistering and pain severity to gauge depth and urgency.

**ask:** Is there any blistering or peeling on the burned area, and how would you rate the pain on a scale of 1 to 10?

**Patient:** I don't think there's blistering, but I'm not sure. The pain is around a 6 or 7.

*Note:* Leading: severe burn, infection, sepsis; sunburn less likely. Evidence: pain 6-7, unsure blistering, no fever/chills reported yet. Next: fever, chills, or worsening pain would indicate infection or deeper injury needing urgent care.

**ask:** Do you have a fever, chills, or feel dizzy? Is the pain getting worse over time?

**Patient:** No fever or chills. I don't feel dizzy. The pain isn't getting worse, but it's still sore. I'm a 40-year-old female.

*Note:* Leading: Sunburn likely first-degree, no blistering, no systemic signs, pain stable. Evidence: 6-7 pain, no fever/chills/dizziness, no worsening pain, patient hydrated, 40F female. Decision: self_care; red flag: blistering or fever.

**dispose:** self_care. You have a sunburn, which is painful but not an emergency. Manage at home by: 1) Applying a cool compress or aloe vera gel 2) Taking over-the-counter painkillers like ibuprofen 3) Staying hydrated 4) Avoiding further sun exposure. Seek urgent care if you develop blisters, fever, or worsening pain.

---

### mtm-81854d3182

**Patient:** My stomach has been hurting for several days, and the pain is persistent. What should I do? Should I go to the hospital?

*Note:* Leading: appendicitis, gastroenteritis, or early appendicitis; ectopic pregnancy still to rule out. Evidence: persistent abdominal pain for days. Next: location and character of pain to narrow diagnosis.

**ask:** Hello, where exactly does it hurt?

**Patient:** Above the belly button.

*Note:* Leading: appendicitis, early cholecystitis, intra-abdominal infection; dangerous: ruptured ectopic if applicable. Evidence: pain localized above umbilicus, persistent for days. Next: fever presence or absence will help differentiate inflammatory vs infectious etiology.

**ask:** Do you have a fever?

**Patient:** I don't think so.

*Note:* Leading: gastroenteritis or early appendicitis; ectopic still to rule out. Evidence: pain above navel, no fever, mild diarrhea. Next: severity and duration of diarrhea, any blood, vomiting, or worsening pain.

**ask:** Do you have diarrhea?

**Patient:** A little.

*Note:* Leading: foodborne illness or infection; appendicitis; consider bowel obstruction. Evidence: persistent pain above belly button, mild diarrhea, no fever. Next: clarifying pain quality and recent food exposure will help differentiate between infectious and obstructive causes.

**ask:** Did you eat something bad? Is it a dull pain or sharp pain?

**Patient:** I ate the same things as my roommate before the pain started.

*Note:* Leading: gastroenteritis or food poisoning; appendicitis less likely; rule out ischemic colitis. Evidence: dull pain above navel, mild diarrhea, recent shared meals. Next: details of what was eaten will clarify exposure source or pattern.

**ask:** What did you eat?

**Patient:** Dull pain.

*Note:* Leading: food poisoning or gastroenteritis; appendicitis still possible. Evidence: dull pain above belly button, ate same food as roommate, mild diarrhea. Next: localizing pain to stomach vs intestines helps differentiate gastritis from bowel involvement.

**ask:** Can you tell if the pain is in your stomach or intestines?

**Patient:** Shanghai soup dumplings from the school gate.

*Note:* Leading: viral gastroenteritis or food poisoning; appendicitis still to rule out. Evidence: dull persistent pain above belly button, mild diarrhea, ate same food as roommate, nausea. Next: presence of vomiting or sour burping would indicate gastritis or ulcer rather than infection.

**ask:** Do you have nausea, vomiting, acid reflux, or burping with sour liquid?

**Patient:** I can't tell. I feel a bit nauseous.

*Note:* Leading: appendicitis, gastritis, ulcer; dangerous: ruptured ectopic still to rule out. Evidence: periumbilical pain, dull, nausea, ate same food as roommate. Next: upper left pain would suggest splenic or gastric issue; absence helps focus on midgut sources.

**ask:** Is the pain in the upper left abdomen?

**Patient:** It's just above the belly button, in the middle.

*Note:* Leading: central abdominal pathology; appendicitis; gastroenteritis; dangerous: internal bleeding or perforation. Evidence: dull persistent pain above belly button, slight nausea, ate same food as roommate. Next: exact distance will clarify central vs localized source and guide further assessment.

**ask:** How many centimeters above the belly button?

**Patient:** Within about six or seven centimeters above the belly button. It hurts right above the belly button.

*Note:* Leading: appendicitis or gastroenteritis; appendicitis still critical. Evidence: pain above belly button, mild nausea, no fever, little diarrhea. Next: tenderness in right lower quadrant would suggest appendicitis; absence helps rule out peritoneal irritation.

**ask:** Do you have pain at the outer middle third of the line connecting the right anterior superior iliac spine and the belly button? Press and check.

**Patient:** I don’t understand.

*Note:* Leading: likely enteritis from contaminated food. Evidence: dull mid‑abdominal pain, mild nausea, recent shared meal, no fever, no localized tenderness. Decision: low‑risk, routine home care, no red flag.

**dispose:** routine. This appears to be a mild gastrointestinal upset (likely enteritis). Manage symptoms at home with rest and hydration. Avoid rich or fatty foods. If the pain becomes sharp, localizes to the lower right abdomen, or if you develop a high fever or inability to keep fluids down, seek medical attention sooner.
