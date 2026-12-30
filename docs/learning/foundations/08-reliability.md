# 8. How to know if the system works

“It gave the right answer once” and “the system reliably answers the right question using the right evidence” are different claims. To get from one to the other, identify exactly what success means, measure it, and look for cases where the measurement gives you false confidence.

## Start by separating four questions

| Question about an answer | Example check |
| --- | --- |
| Can our program read it? | Parse the output and check its fields. |
| Did our tools get the requested fact? | Check the SQL row's company, period, metric, unit and value. |
| Does the final text answer the user? | Require the winning quarter, correct amount and relevant management commentary. |
| Can a reader verify each part? | Check the cited PDF and page and whether the passage supports the claim. |

A single yes in the table gives you one useful piece of information. It cannot cover the other rows. An app can return a readable answer, make a wrong database query, and still get the expected amount from a paragraph. That happened in the historical `HYB-01` benchmark. The agent selected a $69,138 million iPhone row through SQL. The report text also contained $124.3 billion company-wide revenue, which the final answer used. The numeric answer check passed. The new grader also checks the tool result. [Archived benchmark record](../../../evals/results_agent_v2_pre_patch.json#L872)

## Why it works · Tests are statements about specific behavior

A test specifies a condition and makes an assertion. “Given an accounting value `(248)`, the numeric parser should yield `-248`” is a useful small assertion. It can catch errors in a Python transformation without depending on the model. A **unit test** isolates one part. An **integration test** exercises cooperating parts. An **end-to-end check** starts at the user's entry point and follows the real route through its dependencies. A **mock** supplies a controlled output in place of a real dependency so you can test what happens next. A fake SQL error can prove the workflow takes the retry branch when an exception occurs. It tells you nothing about the model's chance of choosing the right metric.

For a deterministic function you can often assert exact output. For an AI task there may be many acceptable strings for the same answer. Operationalize the requirement by deciding what must be present and what must be supported. For “what did Cook highlight?”, you might require the speaker to be Cook, the context to be Apple's Q1 release, and the highlighted ideas to be grounded in page 1. That makes the rubric about the user's intent rather than one exact phrase.

## An evaluation measures a defined population and criterion

An **evaluation set** is a list of tasks with expected labels, answers or supporting evidence. Its purpose is to approximate the cases you care about. Choose a broad enough set to spot common failures. Your project's set has 40 questions across SQL, RAG, hybrid and trap types. A score of `40/40` on the final clean run (`39/40` on the pre-patch run) tells you the observed pass count under that rubric. It has much less to say about reports or users outside the tested examples. The company mix, question mix, and scoring rules affect what the result represents. A **held-out** set contains examples you did not use to guide improvements. It helps discover whether the system improved generally or was adapted to familiar questions.

### Make the measurements precise

**Accuracy** often means correct outcomes divided by all evaluated outcomes for a fixed task. Route accuracy can check one label per question. **Recall** asks how many of the items you wanted were found. If a question needs two passages and retrieval found one, recall is one half for that case. **Precision** asks how much of what you returned was relevant. If you return five passages and only one is relevant, precision is one fifth. Giving more passages can improve recall and lower precision, so the app must choose how much noise and prompt length it can tolerate. **Recall at five** restricts the calculation to the first five results.

**Faithfulness** asks whether answer claims are supported by the supplied evidence. **Context recall**, as used in a RAG evaluation, asks whether the available context covers what the reference answer needs. They can disagree. If the model says only one of three relevant facts and supports that one, it can be faithful yet incomplete. If retrieval brought all three facts and the model used them incorrectly, context recall can be high while answer quality is low. The project records results from RAGAS, an automated evaluation framework. Keep track of how many jobs produced scores. A mean across completed jobs doesn't tell you how every omitted job would have scored.

### A grader can miss the thing you care about

The saved agent grader for numerical tasks searches for expected magnitudes in the final text. It does not require that the right number came from a correctly selected row. The saved RAG score for the agent checks for page-number overlap in citations. The baseline checks page-number overlap among retrieved chunks. An expected page number can occur in many PDF files. A citation metric ought to include the source filename and also test whether the identified evidence supports the claim. Clarifying the criterion is often more important than collecting a few extra decimal places in the score.

An **ablation** changes one component while holding as much else as possible fixed. If you want to know whether reranking helped, use the same questions, generation model, candidate pool, and scoring rule, and compare fusion alone with fusion plus reranking. Switching several things at once can tell you which full configuration won. It will not isolate the contribution of the reranker.

## What the numeric verifier can and cannot establish

The verifier in the current project extracts numbers from the answer and evidence and looks for approximate matches, with some scale normalization. This can catch an amount that appears nowhere in the input. It can also accept the wrong statement when the same number is elsewhere in the evidence. Think about an annual row and a quarterly row with similar amounts or the same number occurring under two different years. A match to the number by itself does not prove a match to the fact. A stronger check would compare a structured claim with values tied to their subject, period, metric, unit, sign, and source. Qualitative support needs its own check too.

This also explains **abstention**. When the evidence is insufficient, a good system can say it cannot determine the answer from the indexed reports. An unsupported question and a recoverable infrastructure error are useful to distinguish in diagnostics. If the UI shows a refusal or abstention, inspect route and state rather than assuming the company never reported the fact.

## How you investigate performance

**Latency** is time from start to completion of a request. **Throughput** is how much work finishes per unit time. A GPU can have high output token throughput while one request is slow due to queuing or multiple steps. **Wall time** is elapsed time. The project's benchmark also calculates **net** time with recorded client pacing excluded. To the user staring at the page, wall time is the meaningful duration. The difference can show where optimization is possible.

Sort measured durations. The **median** or p50 is around the middle. The **p95** describes a point near the slow end, where about 95% of observations are at or below it. A system with a decent median can still have a poor experience for longer queries. Measurements matter most when you explain the run conditions and count. A **trace** follows one query through its nodes. **Langfuse** can collect those traces. If a hybrid answer is slow, trace timing can help you distinguish repeated SQL retries, slow retrieval, provider pacing and answer generation. [Tests, graders and trace details](../08-testing-and-evaluation.md)

## Check your understanding

Your system retrieves the correct Apple Q1 page 1, cites it, and writes a made-up quantitative claim about Apple Intelligence's contribution to revenue. Which measurements might pass? Which should fail? Devise one rule that catches the problem using the supplied evidence.

**Check.** Retrieval and even filename-plus-page citation checks can pass. Faithfulness and quantitative grounding should fail because the paragraph doesn't report a numerical contribution. Require each substantive numeric claim to be supported by compatible evidence for the same metric and interpreted relationship. For causal claims, require evidence that actually estimates the causal effect. The source quote alone cannot meet that requirement.

[Next lesson · Why models use time and memory](09-inference.md)
