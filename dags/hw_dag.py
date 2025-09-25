from pathlib import Path
import sys, os, datetime as dt
from airflow.models import DAG
from airflow.operators.python import PythonOperator

DAGS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DAGS_DIR.parent
os.environ["PROJECT_PATH"] = str(PROJECT_ROOT)

# Добавим корень проекта и каталог dags в sys.path для импортов
for p in (str(PROJECT_ROOT), str(DAGS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

sys.path.insert(0, '/opt/airflow/dags')

from modules.pipeline import pipeline
from modules.predict import predict  # <-- импортируем функцию predict

args = {
    'owner': 'airflow',
    'start_date': dt.datetime(2022, 6, 10),
    'retries': 1,
    'retry_delay': dt.timedelta(minutes=1),
    'depends_on_past': False,
}

with DAG(
        dag_id='car_price_prediction',
        schedule="00 15 * * *",
        default_args=args,
        catchup=False,
) as dag:

    pipeline_task = PythonOperator(
        task_id='pipeline',
        python_callable=pipeline,
    )

    predict_task = PythonOperator(
        task_id='predict',
        python_callable=predict,
    )

    # Устанавливаем порядок выполнения
    pipeline_task >> predict_task
