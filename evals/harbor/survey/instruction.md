Use the installed umriss CLI to prepare a synthetic survey in /study. Save all deliverables under /study/submission. Use command help to check flags.

1. Search the built-in Umriss skills for guidance on aggregate survey percentages. Save the complete search JSON as search.json and the full JSON from showing the relevant skill as skill.json.
2. Build and inspect a battery with ID commute, name Commute, wave W1, topic Travel and context City residents. Use the stem "Did you travel this way last week?" for three separate nominal items. Each has options Yes (code 1) and No (code 2), in that order. The item IDs, item text and Yes shares are bus / Bus / 60%, bike / Bicycle / 35%, walk / Walking / 75%. The remainder for each item answered No. Compile to metadata.json.
3. Generate 12 support prompts using preset pattern-coverage, seed 42 and tag commute. Keep all generated files directly in submission. Run umriss next for this tag using the metadata and prompt directory, saving its JSON as next.json. Report the next step and whether all options are covered.

Stop before exporting Jobs or calling any survey model. Do not install packages or access the network.
