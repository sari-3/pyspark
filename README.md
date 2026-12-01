# PySpark for Data Engineering — course files (Databricks Free Edition)

Digital Futures | Engineering Tomorrow. Together.

## Getting started
1. In Databricks, open **Workspace**, then your home folder, and choose **Import**. Drop in `pyspark_course.zip`.
   Databricks unzips it into a `pyspark_course` folder.
2. In **Catalog**, open `workspace` > `default`, choose **Create** > **Volume**, and name it `pyspark_course`.
3. Open `pyspark_course_notebook`, connect to **Serverless**, and run the setup cell. It generates the data into your volume.

| File | Purpose |
| --- | --- |
| `pyspark_course_notebook.ipynb` | Your notebook for the day: setup, live-coding examples, checks |
| `exercises.py` | Your work: 12 exercises, a challenge, and 4 optional Week 4 warm-up exercises |
| `test_exercises.py` | The checks, run from the notebook with `check()` |
| `pipeline.py` | The capstone: bronze, silver, gold |
| `generate_data.py` | Builds the Meridian Insurance dataset (fictional, synthetic) |

Free Edition has a daily usage limit: re-run only the cell you changed.
