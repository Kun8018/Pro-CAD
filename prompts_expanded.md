# VerdictCAD — AI Usage Prompts

## ProCAD Development Prompts

1.  Is it possible to proceed with the development process without
    installing Git?
2.  Can the Clarifier fine-tuning code be integrated directly into the
    existing ProCAD project without running the training locally?
3.  Provide the fine-tuning and evaluation code for integration into the
    existing project.
4.  How can the generated code be incorporated into the existing
    codebase without merging entire directories?
5.  How can I upload and integrate the new code into the existing GitHub
    repository?
6.  Explain the purpose and functionality of the generated Clarifier
    add-on code.
7.  How can we address the limitations of the proposed lightweight
    Clarifier fine-tuning approach and improve the existing framework?

## ProCAD-Spec Dataset Questions

1. Why does the script report a little over 7,000 records when the dataset I originally provided had more than 10,000?
2. Why does generating this dataset require this workflow?
3. What is the difference between GLM-5.3 and GLM-5.3-Flash?
4. Will this workflow produce records with Spec Manager annotations?
5. Why are so many records marked `answers_not_landed` while the script is running?
6. Does a filtered record mean it cannot be used? Do the records that were not written need another processing pass?
7. If the goal is to add spec annotations, why do we need a teacher model in this workflow?
8. Which kind of spec annotation does our code expect?
9. Why do the generated training records and the official test split have no UIDs in common if both come from the same source dataset?
10. Do we need to convert the official test set as well?
11. How can I resume the data generation run?
12. What is the expected difference in input and target output for `extract`, `extract_update`, and `questions`? How could I check one sample of each by hand?
13. How does `run_spec_generation.py` call `to_sft_spec_manager_full.py`, and which arguments select the teacher model, batch size, and stage?
14. Where does the generator call `normalize_spec` and `merge_specs`? How do these functions record the source of a value and preserve fields unaffected by a clarification answer?
15. What does `covers_all_values` check, and how could I trace one rejected sample to the condition it failed?
16. How does the resume logic decide which samples to skip? Is it sufficient to keep both the output JSONL and its `.rejected.jsonl` file when restarting?
17. Would deduplicating on UID alone remove valid examples? When should a merge use `(sample_key, skill)` or compare both the UID and the user turns?
18. How can I verify that the `messages` field and role names match the `dataset_info_fragment.json` entry used by LLaMA-Factory?
19. Would checking official test UID overlap after each merge catch records from the wrong split? How could I verify the final file against the official test list?

## Evaluation Prompts
1. What roles do ProCAD-Spec, Clarifier, and CADDesigner play?
2. What does the evaluation plan add to Pro-CAD?
3. Why test two descriptions of the same part?
4. How are the correct parameter values kept hidden until clarification?
5. How should a question that asks for both hole diameter and plate thickness be answered?
6. How can parameter loss during rewriting be distinguished from parameter loss during extraction?
7. Why do Groups B and C start with the same model and get one revision each?
8. How can unintended changes to previously specified parameters be detected after clarification?
9. What is the difference between ambiguous parameter accuracy and requirement satisfaction rate?
10. If a part has two holes, how can the correct hole be identified for measurement?

## Presentation and Project Discussion

1. What does it mean that the Verifier checks CAD against the specification?
2. Can you revise the presentation script for slides 6–8 to last approximately three minutes, with more explanation of the Verifier?
3. Can you shorten the explanation on slide 8 while preserving its main technical points?
4. Help me prepare for potential questions about the entire project presentation, especially the slides outside my assigned section (slides 6–8).


### Specification Management

1. How can a structured specification represent CAD dimensions and their units?
2. How should missing parameter values be represented in the specification?
3. How can user-stated values be distinguished from answer-confirmed values?
4. How should the Spec Manager handle a clarification answer that contradicts an existing value?
5. How can field-level updates preserve unrelated design features?
6. How can a merge operation record which fields have changed?
7. How can unresolved fields trigger targeted follow-up questions?
8. How should the structured specification be rendered for the Coder?
9. How can repeated clarification questions be avoided?
10. How can we test the specification merge logic with a circular disk example?

### Dataset and Model Training

11. How can we check whether generated specification annotations contain all required values?
12. How can we inspect the distribution of Extract, Update, and Ask examples?
13. How can we identify malformed JSON targets before supervised fine-tuning?
14. How can training and validation splits avoid sharing part identifiers?
15. How does supervised fine-tuning differ from QLoRA?
16. Why is four-bit quantization useful when fine-tuning a 7B model?
17. What do LoRA rank and alpha control?
18. How should training and validation loss curves be interpreted?
19. Why does a low validation loss not necessarily imply accurate CAD geometry?
20. How can the released Spec Manager checkpoint be downloaded and loaded for inference?

### CAD Verification

21. What is the difference between code-level and geometry-level verification?
22. Why can correct numerical literals still produce incorrect geometry?
23. How can CadQuery be used to measure supported geometric features?
24. What is boundary representation, and how does it support geometric verification?
25. How should the Verifier handle a feature that it cannot reliably measure?
26. How can a diagnostic report distinguish actual values from target values?
27. How should measurement-based feedback describe an incorrect disk radius?
28. How can the system handle a CAD program that fails to execute?
29. How can geometric measurement tolerances be defined consistently?
30. How can verification results be passed back to the Coder for a revision?

### Evaluation and Reproducibility

31. How can we compare full rewriting and field-level updating fairly?
32. Why should the first-pass results be used to evaluate parameter preservation?
33. How can the initial STEP model be shared between generic and measured feedback conditions?
34. How can we calculate the rate of changed or dropped correct parameters?
35. How should failed STEP generation be handled when calculating requirement satisfaction?
36. How can deliberately modified reference models be used to test scoring rules?
37. Why should offline scoring be independent of the runtime Verifier?
38. How can paired complete and ambiguous descriptions support a controlled evaluation?
39. What materials should be included to make the CAD generation experiments reproducible?
40. How can we explain the limitations of the proposed framework without claiming unverified improvements?
