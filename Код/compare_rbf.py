"""Reproduce the RBF comparison using the engine embedded in Neurosimulator 5."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
APP_SHA256 = "0f7d3bcd2378041b711359609e31635d0c550e83d2cad55fad436092b7880694"
WIDTHS = (0.5, 1.0, 2.0)


def table(project, name, expected):
    rows = list(project.find(f"DataSet[@Name='{name}']"))
    assert len(rows) == len(expected)

    def array(row, key):
        return [float(value.attrib["Value"]) for value in row.find(f"Array[@Name='{key}']")]

    result = []
    for row, source in zip(rows, expected, strict=True):
        assert array(row, "Input") == source["x"]
        assert array(row, "Ideal") == [source["y"]]
        result.append(dict(id=source["id"], y=source["y"], score=array(row, "Calced")[0]))
    return result


def metrics(rows):
    matrix = [[0, 0], [0, 0]]
    for row in rows:
        assert math.isfinite(row["score"])
        matrix[row["y"]][int(row["score"] >= .5)] += 1
    correct = matrix[0][0] + matrix[1][1]
    return {
        "n": len(rows), "correct": correct, "matrix": matrix,
        "accuracy": correct / len(rows),
        "balanced_accuracy": sum(matrix[i][i] / sum(matrix[i]) for i in range(2)) / 2,
        "rmse": math.sqrt(sum((row["score"] - row["y"])**2 for row in rows) / len(rows)),
        "rows": rows,
    }


def verify_persisted_model(path, coefficients, centers, width, training, validation, test):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    offset = lines.index("[RBF-NETWORK:RBF]") + 1
    radial = list(csv.reader(lines[offset:]))
    assert len(radial) == len(centers) == 5
    weights = [float(x) for x in next(line[8:] for line in lines if line.startswith("weights=")).split(",")][:5]
    gaussian = []
    for entry, center in zip(radial, centers, strict=True):
        kind, saved_width, peak, *coordinates = entry
        assert kind == "GaussianFunction" and float(saved_width) == width
        position = [float(v) for v in coordinates]
        assert all(abs(a - b) < 1e-9 for a, b in zip(position, center, strict=True))
        gaussian.append((float(peak), position))

    def basis(x):
        point = [d * v - c for v, (c, d) in zip(x, coefficients, strict=True)]
        return [peak * math.exp(-sum((a - b)**2 for a, b in zip(point, center, strict=True)) / (2 * width**2))
                for peak, center in gaussian]

    def predict(features):
        return sum(weight * activation for weight, activation in zip(weights, features, strict=True))

    fit = [basis(row["x"]) for row in training]
    residual = [predict(features) - row["y"] for features, row in zip(fit, training, strict=True)]
    normal_equations_error = max(abs(sum(row[j] * r for row, r in zip(fit, residual, strict=True))) for j in range(5))
    assert normal_equations_error < 1e-8
    delta = max(abs(predict(basis(sample["x"])) - row["score"])
                for data, metric in (validation, test) for sample, row in zip(data, metric["rows"], strict=True))
    assert delta < 1e-9
    return {"max_saved_model_score_delta": delta, "max_normal_equations_residual": normal_equations_error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nsim", type=Path, help="path to the supplied Nsim5-10s executable")
    parser.add_argument("--output", type=Path, default=ROOT / "Результаты")
    args = parser.parse_args()
    nsim = args.nsim.resolve(strict=True)
    assert hashlib.sha256(nsim.read_bytes()).hexdigest() == APP_SHA256, "Unexpected simulator build"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    samples = json.loads((ROOT / "Данные/split.json").read_text(encoding="utf-8"))
    train, valid, test = [[r for r in samples if r["split"] == s] for s in ("train", "validation", "test")]
    assert [len(r) for r in (train, valid, test)] == [19, 8, 5]
    groups = [{r["group"] for r in rows} for rows in (train, valid, test)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    projects = ROOT / "Проекты"
    val_project = projects / "h5_validated.np4"
    test_project = projects / "final_GUI.np4"
    val_root, test_root = ET.parse(val_project).getroot(), ET.parse(test_project).getroot()
    for project in (val_root, test_root):
        table(project, "TrainData", train)
    mlp_validation = metrics(table(val_root, "CheckData", valid))
    mlp_test = metrics(table(test_root, "CheckData", test))
    weights = "TrainStatus/Array[@Name='Weigths']"
    assert ET.tostring(val_root.find(weights)) == ET.tostring(test_root.find(weights))
    scale = val_root.find("DataProcessor/DataProcessor[@Type='LinearScale']")
    coefficients = [(float(r.get("C")), float(r.get("D"))) for r in scale.findall("InC")]
    for j, (c, d) in enumerate(coefficients):
        values = [d * row["x"][j] - c for row in train]
        assert abs(min(values) + 1) < 1e-12 and abs(max(values) - 1) < 1e-12

    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework/v4.0.30319/csc.exe"
    with tempfile.TemporaryDirectory(prefix="nnsim-rbf-") as directory:
        tmp = Path(directory)
        (tmp / "compare_rbf.cs").write_bytes(Path(__file__).with_suffix(".cs").read_bytes())
        subprocess.run([str(compiler), "/nologo", "/r:System.Xml.Linq.dll", "/out:compare_rbf.exe",
                        "compare_rbf.cs"], cwd=tmp, check=True)
        subprocess.run([str(tmp / "compare_rbf.exe"), str(nsim), str(val_project),
                        str(test_project), str(tmp)], cwd=tmp, check=True)
        with (tmp / "rbf_predictions.csv").open(newline="", encoding="utf-8-sig") as f:
            values = list(csv.DictReader(f))

        def result(which, width, input_rows):
            selected = [r for r in values if r["split"] == which and float(r["width"]) == width]
            assert [int(r["row"]) for r in selected] == list(range(len(input_rows)))
            return metrics([dict(id=sample["id"], y=sample["y"], score=float(row["score"]))
                            for row, sample in zip(selected, input_rows, strict=True)])

        candidates = [dict(width=width, **result("validation", width, valid)) for width in WIDTHS]
        winner = min(candidates, key=lambda r: (-r["balanced_accuracy"], r["rmse"], r["width"]))
        rbf_test = result("test", winner["width"], test)
        center_indexes = [int(i) for i in (tmp / "centers.txt").read_text().split(",")]
        centers = [train[i] for i in center_indexes]
        transformed = [[d * x - c for x, (c, d) in zip(r["x"], coefficients, strict=True)] for r in centers]
        model_path = tmp / "rbf_gaussian.eg"
        checks = verify_persisted_model(model_path, coefficients, transformed, winner["width"], train,
                                        (valid, winner), (test, rbf_test))
        (output / "rbf_gaussian.eg").write_bytes(model_path.read_bytes())

    validation_winner = min([("MLP", mlp_validation), ("RBF", winner)],
                            key=lambda item: (-item[1]["balanced_accuracy"], item[1]["rmse"]))[0]
    rows = dict(engine="Encog 3.3 embedded in the supplied Nsim5-10s.exe", threshold=.5,
                rbf_centers=[r["id"] for r in centers], rbf_validation=candidates,
                rbf_selected_width=winner["width"], rbf_test=rbf_test,
                mlp_validation=mlp_validation, mlp_test=mlp_test,
                validation_winner=validation_winner, verification=checks)
    (output / "model_comparison.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
    for name, result in [("MLP validation", mlp_validation), ("MLP test", mlp_test),
                         ("RBF validation", winner), ("RBF test", rbf_test)]:
        print(f"{name}: {result['correct']}/{result['n']}, RMSE {result['rmse']:.6f}")


if __name__ == "__main__":
    main()
