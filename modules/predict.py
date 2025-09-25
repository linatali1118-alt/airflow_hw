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

def predict():
    data_dir = Path(__file__).resolve().parent.parent / "data"
    test_dir = data_dir / "test"
    pred_dir = data_dir / "predictions"
    model_path = data_dir / "models" / "cars_pipe_202509231630.pkl"

    model = load_model(model_path)
    all_dfs = load_test_data(test_dir)
    make_predictions(model, all_dfs, pred_dir)
    return

if __name__ == '__main__':
    predict()
