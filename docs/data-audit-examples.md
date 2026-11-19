# Rendered training examples (Qwen3.5-2B chat template, thinking off)
Rendered exactly as `train.py::per_turn_examples` does it: `tokenizer.apply_chat_template(..., tools=..., enable_thinking=False)`. Everything outside ⟦TRAIN⟧ is context with loss masked out. One SFT example = one assistant turn, so an episode of 10 assistant turns becomes 10 training examples, each seeing the conversation so far. Note that for each example the prompt ends with `<|im_start|>assistant\n<think>\n\n</think>\n\n` (an empty think block, masked), and the trained completion starts after it. The same empty think block also appears in every earlier assistant turn of the history.

## triage v5 — emergency  (1429 tokens as one render; case `v5-acute-limb-ischaemia-01`)

```text
<|im_start|>system
# Tools

You have access to the following functions:

<tools>
{"type": "function", "function": {"name": "ask", "description": "Ask the patient one question.", "parameters": {"type": "object", "properties": {"question": {"type": "string", "description": "The question to put to the patient."}}, "required": ["question"]}}}
{"type": "function", "function": {"name": "dispose", "description": "Give the final triage decision. Call this once, when you are ready to decide.", "parameters": {"type": "object", "properties": {"level": {"type": "string", "description": "One of emergency, urgent, routine, self_care."}, "advice": {"type": "string", "description": "What to do now, and which warning signs mean seeking help sooner."}}, "required": ["level", "advice"]}}}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>

You are a triage assistant talking to a member of the public about a health concern.
Use the `ask` tool to ask the patient one question at a time until you know enough to decide how urgently
they need care. Then call `dispose` exactly once with your decision and advice.
emergency = call an ambulance or go to A&E now; urgent = be seen today; routine = see a GP within a few
days; self_care = look after yourself at home. You may ask at most 11 questions.
Before you decide, make sure you have asked about:
- how and when it started, how severe it is, and whether it is getting worse;
- other symptoms alongside it (breathing, sweating, nausea, weakness, confusion, fever);
- anything that could be serious but that patients often leave out or play down;
- relevant history (existing conditions, medicines, smoking).
Patients often downplay symptoms. If something serious has not been ruled out, ask about it directly.
When unsure between two levels, choose the more urgent one.<|im_end|>
<|im_start|>user
Sorry to bother you, I have a funny feeling in my leg and my toes look a bit pale. I smoke and I have poor circulation in my legs. I have an irregular heartbeat and I am supposed to take a blood thinner, but I stopped it.<|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=ask>
<parameter=question>
How long has this been going on, and is it changing?
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
It began suddenly about four hours ago and has not improved.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=ask>
<parameter=question>
Do you have a temperature, a rash, a stiff neck or any severe pain?
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
The leg is very painful but no fever and no rash.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=ask>
<parameter=question>
Do you have any medical conditions, take regular medicines, or could you be pregnant?
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
Atrial fibrillation, I stopped my apixaban two weeks ago; also high blood pressure.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=ask>
<parameter=question>
Any pain in your chest, shortness of breath, cold sweats or light-headedness?
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
No, nothing like that: no chest pain, no breathlessness, no fainting.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=ask>
<parameter=question>
Have you seen any blood, been sick, or noticed black stools or dark or bloody urine?
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
I have not seen any blood and I have not been sick; my stools and urine look normal.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=ask>
<parameter=question>
Any weakness, numbness, trouble speaking, vision changes or confusion?
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
My foot feels numb and I cannot move my toes properly.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=ask>
<parameter=question>
Did anyone examine you, and were any abnormal findings noted?
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
The foot is pale, cold and mottled, with no pulse at the ankle and reduced feeling in the toes.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=ask>
<parameter=question>
Are there any recent blood results, scans or other tests you can tell me about?
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
The ECG shows atrial fibrillation; no other tests yet.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=ask>
<parameter=question>
Do you know your recent blood pressure, pulse, temperature or oxygen level?
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
Pulse 107 and irregular, blood pressure 155/89, oxygen 96%.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=dispose>
<parameter=level>
emergency
</parameter>
<parameter=advice>
Call 999 now. A sudden cold, pale, numb leg with no pulse is acute limb ischaemia and needs 999, because the limb is lost within hours.
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧
```

## triage v5 — self_care  (1403 tokens as one render; case `v5-acne-spots-01`)

```text
<|im_start|>system
# Tools

You have access to the following functions:

<tools>
{"type": "function", "function": {"name": "ask", "description": "Ask the patient one question.", "parameters": {"type": "object", "properties": {"question": {"type": "string", "description": "The question to put to the patient."}}, "required": ["question"]}}}
{"type": "function", "function": {"name": "dispose", "description": "Give the final triage decision. Call this once, when you are ready to decide.", "parameters": {"type": "object", "properties": {"level": {"type": "string", "description": "One of emergency, urgent, routine, self_care."}, "advice": {"type": "string", "description": "What to do now, and which warning signs mean seeking help sooner."}}, "required": ["level", "advice"]}}}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>

You are a triage assistant talking to a member of the public about a health concern.
Use the `ask` tool to ask the patient one question at a time until you know enough to decide how urgently
they need care. Then call `dispose` exactly once with your decision and advice.
emergency = call an ambulance or go to A&E now; urgent = be seen today; routine = see a GP within a few
days; self_care = look after yourself at home. You may ask at most 11 questions.
Before you decide, make sure you have asked about:
- how and when it started, how severe it is, and whether it is getting worse;
- other symptoms alongside it (breathing, sweating, nausea, weakness, confusion, fever);
- anything that could be serious but that patients often leave out or play down;
- relevant history (existing conditions, medicines, smoking).
Patients often downplay symptoms. If something serious has not been ruled out, ask about it directly.
When unsure between two levels, choose the more urgent one.<|im_end|>
<|im_start|>user
Sorry to bother you, I'm getting painful spots on my forehead. I use lots of make-up.<|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=ask>
<parameter=question>
Can you tell me how this began and whether it is improving or getting worse?
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
Months on and off.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=ask>
<parameter=question>
Have you had a fever, a new rash, neck stiffness, or really bad pain anywhere else?
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
No scarring so far, no fever; just spots.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=ask>
<parameter=question>
Any pain in your chest, shortness of breath, cold sweats or light-headedness?
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
My chest feels fine, my breathing is normal and I have not been sweaty or dizzy.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=ask>
<parameter=question>
What is your medical history, what medicines do you take, and is pregnancy possible?
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
No medical conditions, no regular medicines, and pregnancy is not possible.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=ask>
<parameter=question>
Is there any bleeding, vomiting or change in the colour of your stools or urine?
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
I have not seen any blood and I have not been sick; my stools and urine look normal.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=ask>
<parameter=question>
Is there any weakness or numbness, difficulty speaking, change in your sight, or confusion?
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
No, no numbness or weakness, my speech and vision are normal and I feel clear-headed.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=ask>
<parameter=question>
Do you have any readings of your blood pressure, heart rate, temperature or oxygen saturation?
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
All normal when last checked: pulse 79, blood pressure 122/76, oxygen 99%.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=ask>
<parameter=question>
Do you have any recent test results, such as bloods, an ECG or scans?
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
No recent tests or scans, as far as I know.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=ask>
<parameter=question>
Has anyone examined you, and what did they find?
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
Mild comedones and a few red pimples on the face, no cysts or scarring.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=dispose>
<parameter=level>
self_care
</parameter>
<parameter=advice>
This is mild acne. Wash gently twice a day, use benzoyl peroxide, and avoid picking. Book a GP appointment if it scars or does not improve in two months.
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧
```

## GSM8K sanity v2 (with the added stop turn)  (532 tokens as one render; case `train-1000`)

```text
<|im_start|>system
# Tools

You have access to the following functions:

<tools>
{"type": "function", "function": {"name": "calculate", "description": "Evaluate an arithmetic expression.", "parameters": {"type": "object", "properties": {"expression": {"type": "string", "description": "Arithmetic with + - * / ** and brackets."}}, "required": ["expression"]}}}
{"type": "function", "function": {"name": "submit", "description": "Submit the final answer. Call this once.", "parameters": {"type": "object", "properties": {"answer": {"type": "string", "description": "The final number only."}}, "required": ["answer"]}}}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>

You solve grade-school maths problems. Use the `calculate` tool for any arithmetic you are not sure of; you may call it several times. When you know the answer, call `submit` once with the final number only.<|im_end|>
<|im_start|>user
John buys a heating pad for $30.  He uses it 3 times a week for 2 weeks.  How much does he spend on each use?<|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=calculate>
<parameter=expression>
30 / (2 * 3)
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
5
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧<tool_call>
<function=submit>
<parameter=answer>
5
</parameter>
</function>
</tool_call><|im_end|>
⟦/TRAIN⟧<|im_start|>user
<tool_response>
Answer recorded.
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

⟦TRAIN⟧Done.<|im_end|>
⟦/TRAIN⟧
```
