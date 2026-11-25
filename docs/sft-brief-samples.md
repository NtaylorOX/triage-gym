# Sample brief-reasoning episodes

Three synthetic episodes (one per level) and one MTMedDialog-derived episode, drawn with a fixed random seed from the final files (not hand-picked). Notes are LLM-written compressions, unvalidated. The MTMedDialog episode is derived from real consultations whose licence is unchecked, so delete that sample before this repo ever goes public. Research artefact, not medical advice.

### v5-subarachnoid-haemorrhage-12

**Patient:** My neck is a bit stiff and I have a sore head, I think I slept wrong. I rarely get headaches. I am a smoker and my mother had a brain aneurysm.

*Note:* Leading: stiff neck, new headache, family aneurysm history; Evidence: none yet; Next: how and when symptoms started, severity, and any precipitating position.

**ask:** How and when did the stiffness and sore head start? Were there any specific activities or positions that triggered it, like sleeping in an unusual position?

**Patient:** The stiffness and sore head came on instantly during exercise and reached its worst in seconds. I was doing some light stretching when it happened. My neck is stiff and I vomited twice, but there's no rash and no temperature.

*Note:* Leading: sudden severe headache during exercise; Evidence: instant onset during stretching, worst ever, vomiting twice, no fever; Next: rule out subarachnoid hemorrhage given sudden onset and family risk factors.

**ask:** Is the headache the worst you've ever had? Are you experiencing any confusion, vision changes, or weakness in your arms/legs?

**Patient:** Yes, the headache was the worst I've ever had. I felt briefly confused and light hurts my eyes. I don't have any medical conditions and don't take regular medications. I'm not pregnant.

*Note:* Leading: possible SAH ruled out focal deficits; Evidence: no weakness, no speech issues, confusion and light sensitivity reported; Next: assess for any other neurological signs before final disposition.

**ask:** Do you have any weakness or numbness in your face, arms, or legs? Are you having trouble speaking or understanding speech?

**Patient:** No, I don't have any weakness or numbness, and I'm not having trouble speaking or understanding speech.

*Note:* Leading: subarachnoid hemorrhage most likely; Evidence: thunderclap onset, worst ever headache, confusion, photophobia, vomiting, aneurysm family history; Decision: emergency because sudden severe headache with neurological red flags requires immediate CT scan and neurosurgical evaluation.

**dispose:** emergency. Go to A&E or call 999 immediately. Your symptoms (sudden severe headache, confusion, light sensitivity, vomiting) could indicate a brain aneurysm or other serious condition. Do not delay care.

---

### v5-calf-dvt-11

**Patient:** Hello, one ankle is more swollen than the other, I am not sure why. I take the contraceptive pill and I have been less active lately.

*Note:* Leading: unilateral ankle swelling; DVT from contraceptive pill or immobility, cellulitis less likely. Evidence: patient opening: one ankle swollen, on contraceptive pill, less active lately. Next: ask about pain, redness, or warmth to assess for inflammation or clotting signs.

**ask:** Is there any pain, redness, or warmth in the swollen ankle?

**Patient:** Yes, it's sore. I haven't noticed redness or warmth. The swelling has been getting worse over the last three days.

*Note:* Leading: DVT risk from pill and reduced activity; injury or infection less likely. Evidence: no recent injuries/surgeries, but less active lately. Next: ask about calf pain or tenderness to evaluate for deep vein thrombosis.

**ask:** Have you had any recent injuries, surgeries, or periods of immobility (like bed rest) in the last few weeks?

**Patient:** No, I haven't had any recent injuries or surgeries. I have been less active lately, but I haven't been on bed rest.

*Note:* Leading: possible DVT; cellulitis less likely without redness/warmth initially. Evidence: left calf swollen, warm and tender; other leg normal; no systemic symptoms. Next: assess urgency and need for imaging based on calf findings.

**ask:** Do you have any pain or tenderness in your calf, or does the swelling extend to your calf?

**Patient:** Yes, the left calf is swollen, warm and tender to touch. I don't have any swelling in the other leg. My arms and legs feel normal, my speech and sight are fine, and I am not confused.

*Note:* Leading: deep vein thrombosis. Evidence: unilateral calf swelling, warmth, tenderness; contraceptive pill use; reduced activity. Decision: urgent because calf swelling with warmth and tenderness indicates possible clot needing ruling out pulmonary embolism.

**dispose:** urgent. You should be seen by a healthcare professional today. Swelling, warmth, and tenderness in the calf could indicate a blood clot (DVT), especially given your use of the contraceptive pill and reduced activity. Seek urgent medical attention to rule out serious complications.

---

### v5-hay-fever-04

**Patient:** Hello, I keep sneezing and my eyes are itchy, it happens every May. It's worse on dry windy days.

*Note:* Leading: seasonal allergies or infection; Evidence: sneezing, itchy eyes, runny nose, worse on dry windy days, no fever, no cough, no breathing difficulty; Next: check for other symptoms or red flags like wheezing or severe pain.

**ask:** Do you have any other symptoms like a runny nose, cough, or difficulty breathing?

**Patient:** I have a runny nose, but no cough or difficulty breathing. It started two weeks ago when the pollen count went up, and it hasn't gotten better. It's worse on dry, windy days. I don't have a fever.

*Note:* Leading: seasonal allergies or infection; Evidence: annual May symptoms, dry windy days, no fever, no chronic conditions, no meds; Next: assess for allergy history or asthma to confirm diagnosis.

**ask:** Do you have a history of allergies, asthma, or other chronic conditions?

**Patient:** I have no history of allergies, asthma, or other chronic conditions. I don't take any regular medications. I'm not pregnant.

*Note:* Leading: seasonal allergies; Evidence: no OTC meds tried, no fever, no respiratory distress, seasonal pattern; Next: evaluate need for treatment or red flags like worsening symptoms.

**ask:** Have you tried any over-the-counter medications or remedies for these symptoms?

**Patient:** No, I haven't tried any over-the-counter medications. I just thought it was seasonal allergies. I don't take any regular medicines.

*Note:* Leading: seasonal allergies; Evidence: annual May symptoms, dry windy days, no fever, no chronic conditions, no meds, no red flags; Decision: self_care because no severe symptoms or red flags present.

**dispose:** self_care. Your symptoms are likely due to seasonal allergies (hay fever). Try over-the-counter antihistamines or nasal sprays. Avoid outdoor exposure on high-pollen days. Seek urgent care if you develop wheezing, severe facial pain, or vision changes.

---

### mtm-28daa76238

**Patient:** I've been having difficulty with bowel movements for the past month, often feeling the urge but unable to pass stool. The stool isn't dry, but I sometimes feel bloated and have no appetite. What should I do?

*Note:* Leading: constipation or obstruction; likely functional, need to rule out serious causes. Evidence: none yet. Next: Ask frequency and stool characteristics.

**ask:** Hello, I'm happy to assist you. Do you have bowel movements once a day? Is the stool formed?

**Patient:** Once a day, but the stool is small in amount and size.

*Note:* Leading: functional constipation likely; rule out structural obstruction. Evidence: once a day, small, formed stool. Next: Inquire about abdominal pain and gas to assess severity.

**ask:** Do you experience abdominal pain? Do you pass gas frequently?

**Patient:** No abdominal pain, but I often pass gas.

*Note:* Leading: consider dietary triggers; evaluate stress impact. Evidence: regular diet, recent spicy food, no anger noted. Next: Assess diet consistency and emotional stressors.

**ask:** Is your diet regular? Do you often eat sweet, sour, spicy, or cold and stimulating foods? Do you get angry or stressed easily?

**Patient:** My diet is fairly regular. I ate some spicy food recently, but I haven't been angry.

*Note:* Leading: functional constipation persists; structural causes unlikely without colonoscopy history. Evidence: no prior colonoscopy, consistent daily pattern. Next: Confirm absence of red flag symptoms.

**ask:** Have you had a colonoscopy?

**Patient:** No.

*Note:* Leading: routine constipation; no red flags. Evidence: daily small stools, no pain or bleeding, stable weight implied. Decision: level: routine (no red flags, functional).

**dispose:** routine. You likely have constipation related to diet and stress. Try increasing fiber intake (fruits, vegetables, whole grains) and drinking more water. Gentle daily exercise, like walking, can help. Avoid holding in bowel movements. See your GP within the next few days if symptoms do not improve or if you notice blood in your stool, unexplained weight loss, or severe pain.
