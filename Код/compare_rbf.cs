using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Xml.Linq;

// Reuse the Encog 3.3 assembly embedded in the supplied Neurosimulator 5 executable.
class CompareRbf
{
    static readonly CultureInfo Invariant = CultureInfo.InvariantCulture;
    static Assembly engine;

    sealed class Sample
    {
        public double[] Input;
        public double Target;
    }

    sealed class Candidate
    {
        public double Width;
        public dynamic Network;
        public double[] Validation;
    }

    static dynamic Create(string type, params object[] args)
    {
        return Activator.CreateInstance(engine.GetType(type, true), args);
    }

    static double Number(XAttribute value)
    {
        return double.Parse(value.Value, Invariant);
    }

    static double[] Vector(XElement row, string name)
    {
        return row.Elements("Array").Single(a => (string)a.Attribute("Name") == name)
                  .Elements("Data").Select(d => Number(d.Attribute("Value"))).ToArray();
    }

    static Sample[] Read(XElement project, string name, XElement[] scale)
    {
        return project.Elements("DataSet").Single(t => (string)t.Attribute("Name") == name)
            .Elements("DataRow").Select(row => new Sample {
                Input = Vector(row, "Input").Select((x, i) => x * Number(scale[i].Attribute("D"))
                                                             - Number(scale[i].Attribute("C"))).ToArray(),
                Target = Vector(row, "Ideal").Single()
            }).ToArray();
    }

    static double SquaredDistance(double[] a, double[] b)
    {
        return a.Zip(b, (x, y) => (x - y) * (x - y)).Sum();
    }

    static int[] ChooseCenters(Sample[] training, int count)
    {
        double[] mean = Enumerable.Range(0, training[0].Input.Length)
                                  .Select(j => training.Average(row => row.Input[j])).ToArray();
        var indexes = Enumerable.Range(0, training.Length);
        var selected = new List<int> { indexes.OrderBy(i => SquaredDistance(training[i].Input, mean)).First() };
        while (selected.Count < count)
            selected.Add(indexes.Except(selected).OrderByDescending(i =>
                selected.Min(j => SquaredDistance(training[i].Input, training[j].Input))).First());
        return selected.ToArray();
    }

    static double[] Predict(dynamic network, Sample[] samples)
    {
        return samples.Select(s => {
            dynamic input = Create("Encog.ML.Data.Basic.BasicMLData", s.Input.Length);
            for (int i = 0; i < s.Input.Length; i++) input[i] = s.Input[i];
            return (double)network.Compute(input)[0];
        }).ToArray();
    }

    static double BalancedAccuracy(double[] scores, Sample[] rows)
    {
        return new[] { 0, 1 }.Average(label => Enumerable.Range(0, rows.Length)
            .Where(i => rows[i].Target == label).Average(i => (scores[i] >= .5 ? 1 : 0) == label ? 1.0 : 0.0));
    }

    static double Rmse(double[] scores, Sample[] rows)
    {
        return Math.Sqrt(scores.Zip(rows, (s, r) => (s - r.Target) * (s - r.Target)).Average());
    }

    static string Format(double value) { return value.ToString("R", Invariant); }

    [STAThread] static int Main(string[] args)
    {
        try {
            if (args.Length != 4)
                throw new ArgumentException("Expected executable, validation NP4, test NP4 and output folder.");
            var app = Assembly.LoadFrom(Path.GetFullPath(args[0]));
            RuntimeHelpers.RunModuleConstructor(app.ManifestModule.ModuleHandle);
            engine = Assembly.Load("encog-core-cs, Version=3.3.0.0, Culture=neutral, PublicKeyToken=3e882172b12155d4");

            var project = XElement.Load(args[1]);
            var scale = project.Element("DataProcessor").Elements("DataProcessor")
                               .Single(p => (string)p.Attribute("Type") == "LinearScale").Elements("InC").ToArray();
            var training = Read(project, "TrainData", scale);
            var validation = Read(project, "CheckData", scale);
            int[] centers = ChooseCenters(training, 5);
            var widths = new[] { .5, 1.0, 2.0 };
            var gaussian = Enum.Parse(engine.GetType("Encog.MathUtil.RBF.RBFEnum", true), "Gaussian");
            dynamic trainingData = Create("Encog.ML.Data.Basic.BasicMLDataSet",
                training.Select(s => s.Input).ToArray(), training.Select(s => new[] { s.Target }).ToArray());

            var candidates = new List<Candidate>();
            foreach (var width in widths) {
                dynamic network = Create("Encog.Neural.RBF.RBFNetwork", scale.Length, centers.Length, 1, gaussian);
                for (int i = 0; i < centers.Length; i++) {
                    network.SetRBFFunction(i, (dynamic)gaussian, training[centers[i]].Input, width);
                    network.RBF[i].Width = width;
                    if ((double)network.RBF[i].Width != width)
                        throw new InvalidOperationException("Gaussian width was not applied.");
                }
                dynamic trainer = Create("Encog.Neural.Rbf.Training.SVDTraining", (object)network, (object)trainingData);
                trainer.Iteration();
                trainer.FinishTraining();
                candidates.Add(new Candidate { Width = width, Network = network, Validation = Predict((object)network, validation) });
            }

            var winner = candidates.OrderByDescending(c => BalancedAccuracy(c.Validation, validation))
                                   .ThenBy(c => Rmse(c.Validation, validation)).ThenBy(c => c.Width).First();
            var test = Read(XElement.Load(args[2]), "CheckData", scale);
            var testScores = Predict((object)winner.Network, test);
            string output = args[3];
            Directory.CreateDirectory(output);
            var lines = new List<string> { "split,width,row,score" };
            foreach (var candidate in candidates)
                for (int i = 0; i < validation.Length; i++)
                    lines.Add("validation," + Format(candidate.Width) + "," + i + "," + Format(candidate.Validation[i]));
            for (int i = 0; i < test.Length; i++)
                lines.Add("test," + Format(winner.Width) + "," + i + "," + Format(testScores[i]));
            File.WriteAllLines(Path.Combine(output,"rbf_predictions.csv"), lines);
            File.WriteAllText(Path.Combine(output,"centers.txt"), String.Join(",", centers.Select(i => i.ToString(Invariant))));

            var modelPath = Path.Combine(output,"rbf_gaussian.eg");
            dynamic serializer = Create("Encog.Neural.Rbf.PersistRBFNetwork");
            using (var stream = File.Create(modelPath))
                serializer.Save(stream, winner.Network);
            dynamic saved;
            using (var stream = File.OpenRead(modelPath))
                saved = serializer.Read(stream);
            double roundtrip = Predict((object)saved, test).Zip(testScores, (a, b) => Math.Abs(a - b)).Max();
            if (roundtrip > 1e-9)
                throw new InvalidOperationException("Reloaded RBF predictions differ from the fitted model.");
            Console.WriteLine("Selected Gaussian width " + Format(winner.Width) + ", model reload delta " + Format(roundtrip));
            return 0;
        }
        catch (Exception e) {
            Console.Error.WriteLine(e);
            return 1;
        }
    }
}
