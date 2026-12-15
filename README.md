\# Arabic Restaurant Review Sentiment Analysis (XLM-RoBERTa)



Fine-tuning `cardiffnlp/twitter-xlm-roberta-base-sentiment` for 3-class Arabic sentiment analysis on 10,054 restaurant reviews, with a focus on improving `neutral` class representation and `F1-Macro`.



\## Label Mapping

\- \*\*Negative (`0`):\*\* 1 star

\- \*\*Neutral (`1`):\*\* 2–3 stars

\- \*\*Positive (`2`):\*\* 4–5 stars



\## Setup \& Key Settings

\- \*\*Platform:\*\* Google Colab

\- \*\*Max Length:\*\* `256`

\- \*\*Random Seed:\*\* `42`



\## Test Results

\- \*\*Test F1-Macro:\*\* `\~0.6284`

\- \*\*Test Accuracy:\*\* `\~0.6405`

\- \*\*Test Loss:\*\* `\~0.9054`



\## Repository Contents

\- `\*.ipynb`: Final Colab notebook with training, evaluation, confusion matrix, and inference cell.

\- `confusion\_matrix\_xlmr.png`: Test set confusion matrix visualization.

\- `README.md`: Project overview and results summary.



> \*\*Note:\*\* Trained model weights (`saved\_xlmr\_sentiment`) and dataset files are stored on Google Drive rather than committed directly to GitHub due to file size limits.

