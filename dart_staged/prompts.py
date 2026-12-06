"""Prompt strings copied verbatim from nsivaku/dart (dart.py, aligner.py @ 61e8e84).
Do not edit: changing these changes the method."""

VQA_PROMPT = """{}

Answer the question with only {}, then provide step-by-step reasoning for the answer. Finally, provide a confidence score from 0-1 for your answer (0 meaning not confident at all, 1 meaning complete confidence)

You must output in the following format:
Answer: [answer]
Reasoning: [reasoning]
Confidence: [confidence]
"""

DEBATE_PROMPT_NO_TOOLS = """Carefully review the following solutions from other agents as additional information, and provide your own answer and step-by-step reasoning to the question.
                
Clearly state which point of view you agree or disagree with and why. Each reasoning and answer is equally valid. Do not put extra weight or emphasis on longer reasonings. Analyze each justification objectively and do not overthink the answers.

{}

Output your response in the following format:

Reasoning: [reasoning for your answer to the original question based on the other agents responses]
Answer: [your answer to the orignal question]

You must follow the provided format no matter what. This rule is unbreakable."""

PLANNING_PROMPT = """Here was the initial prompt: {}\n\nCarefully review the following solutions from other agents for the provided question. Now, analyze what disagreements are occuring between the different agents.

{}

You have the ability to call on different experts, each with their own specialized capabilities. Based on the disagreements you observed, pick out the set of experts (could be just one) that would be best equipped to solve all the disagreements.

Here are all the experts, their inputs, and their capabilities/usage:

"spatial" (input: list. objects that have confused spatial relations) - Has perfect understanding of spatial relations between objects. Use this when agents are unsure about the placement of items in a scene.
"ocr" (input: none)- Can correctly read all text in an image. Use this when agents have differing views on what the text is in an image.
"grounder" (input: list. objects you are trying to find) - Will find any object if it is an image, otherwise it will return nothing. Use this when agents are not agreeing on what's present in an image.
"detector" (input: none) - Will provide a list of objects in the image, their counts, and their bounding boxes. Only use this when agents are differing in their counts of objects in an image.
"captioning" (input: list) - Can give a detailed description of what's going in the image relevant to the question. Use this when agents might need a better idea of the general scene or descriptions of specific objects.
"reasoning" (input: none) - Has better world knowledge and advanced reasoning capabilities about what might be going on in an image. Use this when agents are confused or conflicting in their inferences about the scene.
"attribute" (input: list. objects you want attributes for) - Will give information on different features of objects in the image, including color, properties, catgories, and more. Use this when agents are confused about the features of relevant objects and need many surface level features.

Output the expert(s) you need to resolve the disagreements to answer the original question: {}. This should be a JSON with this format like this. You can call more or less experts than this as needed:

{{
    "experts": ["grounder", "attribute", "ocr"],
    "inputs": {{
        "grounder": {{
            "disagreement": "Agent 1 mentioned that there is a cat, but Agent 2 said there is no cat and instead said it is a dog.",
            "justification": "The grounder will help resolve the disagreement about the presence of a cat or dog in the image.",
            "arguments": ["cat", "dog"]
        }},
        "attribute": {{
            "disagreement": "Agent 1 said the flower is red, Agent 2 said it is orange, and Agent 3 did not specifically mention anything about the flower. There also was confusion about the details of the car.",
            "justification": "The attribute expert will help resolve the disagreement about the color of the flower and provide details about the car.",
            "arguments": ["flower", "car"]
        }},
        "ocr": {{
            "disagreement": "Agents conflict on the text they see in the image.",
            "justification": "The OCR expert will see the text in the image and resolve the disagreement.",
            "arguments": []
        }}
    }}
}}

Now give the expert output in the given format for the previous agent solutions and the question provided above. Do not be redudant on disagreements unless the expert is adding new information that better resolves the disagreement. If all agents agree on their overall answer, you do not need to call any experts. If there are no disagreement on the overall answer, output an empty JSON object like this: {{}}."""

DEBATE_PROMPT_WITH_TOOLS = """Carefully review the following solutions from other agents as additional information, and provide your own answer and step-by-step reasoning to the question.
                    
Clearly state which point of view you agree or disagree with and why. Each reasoning and answer is equally valid. Do not put extra weight or emphasis on longer reasonings. Analyze each justification objectively and do not overthink the answers.

{}

We also have these experts that were used to resolve disagreements among the agents: {}

Here are their outputs:
{}

Since the experts have greater knowledge in their domains, you should defer to their outputs when reasoning about the question. If something in the agent solution contradicts the experts, assume that the expert is right. Carefully analyze the expert outputs and the agent solutions, then provide your own answer and step-by-step reasoning to the question.

Output your response in the following format:

Reasoning: [reasoning for your answer to the original question based on the other agents responses]
Answer: [your new answer to the orignal question]
Confidence: [confidence score for your new answer]

Some example outputs:

Reasoning: I agree with Agent 1's reasoning that the answer is A because it aligns with the expert's analysis. The expert confirmed that the condition described in the question is consistent with the findings in the image.
Answer: Option A
Confidence: 0.95

Reasoning: I disagree with Agent 2's reasoning that the answer is B. The expert's analysis suggests that the it is more likely to be A, as it matches the what is described in the question and the findings in the image.
Answer: Option A
Confidence: 0.90

Reasoning: I agree with Agent 1 and 3's reasoning that the answer is C. Although the expert's analysis supports this conclusion, the evidence provided by the expert tool is not compelling enough to go against the other agents' reasoning.
Answer: Option C
Confidence: 0.80

You must follow the provided format no matter what. This rule is unbreakable."""

AGGREGATOR_PROMPT = """You are an aggregator model that will be given an image, question, and set of answer choices. Your tasks is to select the best final answer for the question. You will also be given various sources of information to help inform your decision. Each answer was generated by a different agent, and these agent will provide their reasoning for why they gave their answer. You will also be given tool outputs from expert models that directly relate to the question and were used to resolve disagreement among the answering agents. Feel free to defer to these expert tool outputs if the answers contradict the info from the tools.

The question is: {}

Here are the different agent answers:
{}

Here are the tool outputs:
{}

Now based on the provided information, provide your step-by-step reasoning for selecting the best, most correct answer to the question provided. Then, give your confidence in your selected answer.

Output in the following format:

Reasoning: [reasoning]
Answer: [answer]
Confidence: [confidence]
"""

ALIGNER_PROMPT = """You are an aligning agent. That means that you determine whether or not two different outputs are misaligned (0) or aligned (1). 
An expert output has provided a response to a disagreement between multiple different agents. Your task is to determine whether or not the expert output is aligned with a single agent's output.
Reason about the alignment of the agent output with the expert output. Then, output a 0 if the agent output is not aligned with the expert's output, and a 1 if it is aligned.

Output Format:
{{
    "reasoning": "Your reasoning for the alignment of the agent output with the expert output.",
    "alignment": "0 if the agent output is not aligned with the expert's output, and 1 if it is aligned."
}}

Disagreement: {disagreement}
Expert Output: {expert_output}
Agent Output: {agent_output}"""  # was an f-string; use .format(disagreement=, expert_output=, agent_output=)

PLANNER_SYSTEM = "You are a tool planning agent. Follow the user prompt and output only a JSON as directed.."

# copied verbatim from modules/vlm.py [C]
VLM_TYPES = {
    'reasoning': 'Based on the image and in the context of the question, provide your most advanced and detailed reasoning about what is happenning the image to help answer the question. Output as raw text in paragraphs/sentences. Try not to actually mention what you think the answer to the question is. Simply point out physical features or reasons that could directly point to the answer. Leave out information that does not directly relate to the question.',
    'captioning': 'Based on the image (with a focus on what\'s mentioned in the question and it\'s surroundings), caption the image to the best of your ability.',
    'attribute': 'Based on the image, describe the attributes of the objects relevant to answering the question. This should include the color of the object, its state (e.g. still, open, closed, charging, etc.), and the category (adjusted to the question) of the object. Also, include the negative attributes, meaning that you tell me what attributes the relevant objects do not have.'
}


# =============================================================================
# Paper versions, transcribed from DART Appendix E (arXiv 2512.07132) [P].
# These are what the pipeline uses. Line breaks are reconstructed (PDF text loses
# them); words, spelling and punctuation follow the PDF. Placeholders use <<...>>
# and are filled with str.replace so the JSON braces need no escaping.
# Planner and Discussion differ from the code's prompts above; the initial-answer,
# agreement and aggregator prompts are identical to the code's, so those are reused.
# =============================================================================
PAPER_PLANNING_PROMPT = """Here was the initial prompt: <<INITIAL_PROMPT>>

Carefully review the following solutions from other agents for the provided question. Now, analyze what disagreements are occurring between the different agents.

<<GROUPED_SOLUTIONS>>

You have the ability to call on different experts, each with their own specialized capabilities. Based on the disagreements you observed, pick out the set of experts (could be just one) that would be best equipped to solve all the disagreements.

Here are all the experts, their inputs, and their capabilities/usage:

"spatial" (input: list. objects that have confused spatial relations) - Has perfect understanding of spatial relations between objects. Use this when agents are unsure about the placement of items in a scene.
"ocr" (input: none)- Can correctly read all text in an image. Use this when agents have differing views on what the text is in an image.
"grounder" (input: list. objects you are trying to find) - Will find any object if it is an image, otherwise it will return nothing. Use this when agents are not agreeing on what's present in an image.
"detector" (input: none) - Will provide a list of objects in the image, their counts, and their bounding boxes. Only use this when agents are differing in their counts of objects in an image.
"captioning" (input: list. objects you want captions for) - Can give a detailed description of what's going in the image relevant to the question. Use this when agents might need a better idea of the general scene or descriptions of specific objects.
"attribute" (input: list. objects you want attributes for) - Will give information on different features of objects in the image, including color, properties, catgories, and more. Use this when agents are confused about the features of relevant objects and need many surface level features.
"reasoning" (input: list. objects you want reasoning for) - Has better world knowledge and advanced reasoning capabilities about what might be going on in an image. Use this when agents are confused or conflicting in their inferences about the scene. This is essentially a meta-reasoning agent that intervenes when models have different conclusions based on the same assumptions.

Output the expert(s) you need to resolve the disagreements to answer the original question: . This should be a JSON with this format like this. You can call more or less experts than this as needed:

{
    "experts": ["grounder", "attribute", "ocr"],
    "inputs": {
        "grounder": {
            "disagreement": "Agent 1 mentioned that there is a cat, but Agent 2 said there is no cat and instead said it is a dog.",
            "justification": "The grounder will help resolve the disagreement about the presence of a cat or dog in the image.",
            "arguments": ["cat", "dog"]
        },
        "attribute": {
            "disagreement": "Agent 1 said the flower is red, Agent 2 said it is orange, and Agent 3 did not specifically mention anything about the flower. There also was confusion about the details of the car.",
            "justification": "The attribute expert will help resolve the disagreement about the color of the flower and provide details about the car.",
            "arguments": ["flower", "car"]
        },
        "ocr": {
            "disagreement": "Agents conflict on the text they see in the image.",
            "justification": "The OCR expert will see the text in the image and resolve the disagreement.",
            "arguments": []
        }
    }
}

Now give the expert output in the given format for the previous agent solutions and the question provided above. Do not be redudant on disagreements unless the expert is adding new information that better resolves the disagreement. Do not add an expert unless absolutely necessary.
Reminder, the question is: <<QUESTION>>"""

PAPER_DISCUSSION_PROMPT = """Carefully review the following solutions from other agents as additional information, and provide your own answer and step-by-step reasoning to the question. Then, give your confidence in your new answer.

Clearly state which point of view you agree or disagree with and why.

<<GROUPED_SOLUTIONS>>

Here is information about the image from expert(s). You should take any information presented in this as factual unless you truly notice something wrong with the expert info (and make sure to state this).

<<TOOL_OUTPUTS>>

Output your response in the following format:

Reasoning: [reasoning for your answer to the original question based on the other agents responses]
Answer: [new answer]
Confidence: [confidence]

Some example outputs:

Reasoning: I agree with Agent 1's reasoning that the answer is A because it aligns with the medical expert's analysis of the CT scan. The medical expert confirmed that the condition described in the question is consistent with the findings in the image.
Answer: Option A
Confidence: 0.65

Reasoning: I disagree with Agent 2's reasoning that the answer is B. The medical expert's analysis suggests that the condition is more likely to be A, as it matches the symptoms described in the question and the findings in the image.
Answer: Option A
Confidence: 0.95

Reasoning: I agree with Agent 1 and 3's reasoning that the answer is C. The medical expert's analysis supports this conclusion, as it aligns with the findings in the image and the symptoms described in the question.
Answer: Option C
Confidence: 0.30

You must follow the provided format no matter what. This rule is unbreakable."""
