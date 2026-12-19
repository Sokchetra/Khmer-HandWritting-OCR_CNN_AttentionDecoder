# Khmer Handwritten Line OCR — CV course dataset v1.0-gold

Line-level handwritten text from CADT Computer Vision students' own notebooks.
Each page was transcribed independently by two students. **This release keeps only
lines where both transcriptions are exactly identical**, so every label was confirmed

| split | lines | pages | writers |
|---|---|---|---|
| train | 1606 | 363 | 36 |
| val | 194 | 53 | 6 |
| test | 217 | 51 | 6 |

Splits are by writer: no writer's handwriting appears in more than one split.
The set is small: fine-tune a pretrained model and/or combine it with the public
Khmer handwriting datasets from the course list. Report final scores on `test`.

## Files
- `train/`, `val/`, `test/` — line images + `metadata.csv`
  (`file_name, text, script, legibility, page_id, writer_id`)
- `stats.json` — counts

`tier`: **gold** = both annotators typed exactly the same text; **silver** = the two
versions differed by at most 10% of characters (the more complete one is kept), so
expect small label noise. Train on both; also report test CER on gold lines alone.

`script` is derived from the characters in the text (khmer / latin / mixed / other).
Text is Unicode NFC with zero-width spaces removed.

## Load
```python
from datasets import load_dataset
ds = load_dataset("imagefolder", data_dir="khmer_hw_ocr_v1.0")
# ds["train"][0] -> {'image': <PIL>, 'text': '...', 'script': 'khmer', ...}
```
or with pandas: `pd.read_csv("khmer_hw_ocr_v1.0/train/metadata.csv")`.

## Rules
For this course only. Do not redistribute or upload publicly. Do not try to
identify writers. Report your final scores on `test` only once, after choosing
your model on `val`.
