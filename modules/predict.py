from pathlib import Path
import pandas as pd
import dill
import json

def load_model(model_path: Path):
    """Загрузить модель через dill"""
    with open(model_path, 'rb') as f:
        model = dill.load(f)
    return model

def load_test_data(test_dir: Path):
    """Прочитать все JSON-файлы в папке и вернуть список DataFrame"""
    all_dfs = []

    for json_file in test_dir.glob("*.json"):
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if isinstance(data, dict):
            df = pd.DataFrame([data])
        elif isinstance(data, list):
            df = pd.DataFrame(data)
        else:
            raise ValueError(f"Unsupported JSON format in {json_file}")

        all_dfs.append(df)

    return all_dfs

def make_predictions(model, all_dfs, pred_dir: Path):
    """Сделать предсказания для всех DataFrame и сохранить в CSV"""
    all_predictions = []

    for df in all_dfs:
        preds = model.predict(df)
        df_pred = pd.DataFrame({
            "id": df.index,
            "prediction": preds
        })
        all_predictions.append(df_pred)

    if not all_predictions:
        print("No files found to predict!")
        return

    result = pd.concat(all_predictions, ignore_index=True)
    pred_dir.mkdir(exist_ok=True)
    output_file = pred_dir / "predictions.csv"
    result.to_csv(output_file, index=False)
    print(f"Predictions saved to {output_file}")
    return result

def get_latest_model(models_dir: Path):
    """Берёт самый свежий .pkl-файл из папки models"""
    model_files = sorted(models_dir.glob("*.pkl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not model_files:
        raise FileNotFoundError(f"No model files found in {models_dir}")
    return model_files[0]

def predict():
    data_dir = Path("/opt/airflow/data")
    test_dir = data_dir / "test"
    pred_dir = data_dir / "predictions"
    models_dir = data_dir / "models"

    model_path = get_latest_model(models_dir)
    print(f"Using model: {model_path.name}")

    model = load_model(model_path)
    all_dfs = load_test_data(test_dir)
    make_predictions(model, all_dfs, pred_dir)
    return

if __name__ == '__main__':
    predict()
