"use client";

import { useState, useMemo, useCallback } from "react";
import {
  Card,
  CardHeader,
  CardTitle,
  CardDescription,
  CardContent,
} from "@/components/ui/card";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { Slider } from "@/components/ui/slider";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { Button } from "@/components/ui/button";
import {
  AreaChart,
  Area,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts";
import "katex/dist/katex.min.css";
import { InlineMath, BlockMath } from "react-katex";

// ─── Seeded PRNG (mulberry32) ───────────────────────────────────────────────

function mulberry32(seed: number) {
  let t = (seed + 0x6d2b79f5) | 0;
  return function (): number {
    t = (t + 0x6d2b79f5) | 0;
    let x = Math.imul(t ^ (t >>> 15), 1 | t);
    x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x;
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

function seededNormal(rng: () => number): number {
  const u1 = rng();
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1 + 1e-10)) * Math.cos(2 * Math.PI * u2);
}

// ─── Data Generation: noisy sine ────────────────────────────────────────────

const N_DATA = 30;
const NOISE_SIGMA = 0.35;

function generateSineData(n: number, seed: number) {
  const rng = mulberry32(seed);
  const data: { x: number; y: number }[] = [];
  for (let i = 0; i < n; i++) {
    const x = -1 + (2 * i) / (n - 1);
    const yTrue = Math.sin(Math.PI * x);
    const noise = seededNormal(rng) * NOISE_SIGMA;
    data.push({
      x: Math.round(x * 1000) / 1000,
      y: Math.round((yTrue + noise) * 1000) / 1000,
    });
  }
  return data;
}

const SINE_DATA = generateSineData(N_DATA, 12345);

// ─── Polynomial fitting utilities ───────────────────────────────────────────

function polyDesignMatrix(xs: number[], degree: number): number[][] {
  return xs.map((x) => {
    const row: number[] = [];
    for (let d = 0; d <= degree; d++) {
      row.push(Math.pow(x, d));
    }
    return row;
  });
}

function solveOLS(X: number[][], y: number[]): number[] {
  const p = X[0].length;
  const n = X.length;
  // X^T X
  const XtX: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  const XtY: number[] = new Array(p).fill(0);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < p; j++) {
      XtY[j] += X[i][j] * y[i];
      for (let k = 0; k < p; k++) {
        XtX[j][k] += X[i][j] * X[i][k];
      }
    }
  }
  // Add small ridge for numerical stability
  for (let j = 0; j < p; j++) XtX[j][j] += 1e-8;
  // Solve via Cholesky-like Gaussian elimination
  return gaussianSolve(XtX, XtY);
}

function gaussianSolve(A: number[][], b: number[]): number[] {
  const n = A.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let maxRow = col;
    for (let row = col + 1; row < n; row++) {
      if (Math.abs(M[row][col]) > Math.abs(M[maxRow][col])) maxRow = row;
    }
    [M[col], M[maxRow]] = [M[maxRow], M[col]];
    const pivot = M[col][col];
    if (Math.abs(pivot) < 1e-12) continue;
    for (let j = col; j <= n; j++) M[col][j] /= pivot;
    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const factor = M[row][col];
      for (let j = col; j <= n; j++) M[row][j] -= factor * M[col][j];
    }
  }
  return M.map((row) => row[n]);
}

function polyPredict(coeffs: number[], x: number): number {
  let result = 0;
  for (let d = 0; d < coeffs.length; d++) {
    result += coeffs[d] * Math.pow(x, d);
  }
  return result;
}

// ─── Information Criteria Computation ───────────────────────────────────────

function computeModelStats(data: { x: number; y: number }[], degree: number) {
  const n = data.length;
  const xs = data.map((d) => d.x);
  const ys = data.map((d) => d.y);
  const X = polyDesignMatrix(xs, degree);
  const coeffs = solveOLS(X, ys);
  const k = degree + 1; // number of parameters

  // Residuals and sigma estimate
  const residuals = ys.map((y, i) => y - polyPredict(coeffs, xs[i]));
  const rss = residuals.reduce((s, r) => s + r * r, 0);
  const sigmaHat = Math.sqrt(rss / n);

  // Log-likelihoods per point
  const logLiks = residuals.map(
    (r) => -0.5 * Math.log(2 * Math.PI) - Math.log(sigmaHat + 1e-10) - (r * r) / (2 * sigmaHat * sigmaHat + 1e-10)
  );
  const totalLogLik = logLiks.reduce((s, l) => s + l, 0);

  // WAIC approximation: using plug-in variance of log-lik
  const meanLL = totalLogLik / n;
  const pWaic = logLiks.reduce((s, l) => s + (l - meanLL) * (l - meanLL), 0);
  const lppd = totalLogLik;
  const waic = -2 * (lppd - pWaic);

  // LOO-CV (leave-one-out cross-validation via analytic shortcut)
  let looSum = 0;
  for (let i = 0; i < n; i++) {
    const xLoo = xs.filter((_, j) => j !== i);
    const yLoo = ys.filter((_, j) => j !== i);
    const XLoo = polyDesignMatrix(xLoo, degree);
    const cLoo = solveOLS(XLoo, yLoo);
    const pred = polyPredict(cLoo, xs[i]);
    const res = ys[i] - pred;
    const sigLoo = Math.sqrt(yLoo.reduce((s, y, j) => s + Math.pow(y - polyPredict(cLoo, xLoo[j]), 2), 0) / (n - 1));
    const ll = -0.5 * Math.log(2 * Math.PI) - Math.log(sigLoo + 1e-10) - (res * res) / (2 * sigLoo * sigLoo + 1e-10);
    looSum += ll;
  }
  const looIC = -2 * looSum;

  // Generate curve for plotting
  const curvePoints: { x: number; y: number }[] = [];
  for (let i = 0; i <= 100; i++) {
    const x = -1 + (2 * i) / 100;
    curvePoints.push({
      x: Math.round(x * 1000) / 1000,
      y: Math.round(polyPredict(coeffs, x) * 1000) / 1000,
    });
  }

  return { coeffs, waic, looIC, k, sigmaHat, rss, totalLogLik, curvePoints };
}

// ─── Bayes Factor helpers ───────────────────────────────────────────────────

function jeffreysLabel(bf: number): { label: string; color: string } {
  const absBf = Math.abs(Math.log10(bf));
  if (absBf < 0.5) return { label: "Kaum erwähnenswert", color: "text-gray-400" };
  if (absBf < 1) return { label: "Substanziell", color: "text-yellow-500" };
  if (absBf < 1.5) return { label: "Stark", color: "text-orange-500" };
  if (absBf < 2) return { label: "Sehr stark", color: "text-red-500" };
  return { label: "Entscheidend", color: "text-red-700" };
}

// ─── Model Weights (Stacking) ───────────────────────────────────────────────

function computeStackingWeights(waicValues: number[]): number[] {
  // Simplified pseudo-BMA weights using WAIC
  const minWaic = Math.min(...waicValues);
  const deltas = waicValues.map((w) => w - minWaic);
  const rawWeights = deltas.map((d) => Math.exp(-0.5 * d));
  const total = rawWeights.reduce((s, w) => s + w, 0);
  return rawWeights.map((w) => w / total);
}

// ─── Main Component ─────────────────────────────────────────────────────────

export default function ModelComparisonLesson() {
  // Section 3: WAIC Calculator state
  const [polyDegree, setPolyDegree] = useState(3);

  // Section 4: Bayes Factor state
  const [priorOdds, setPriorOdds] = useState(50); // percentage for H1
  const [dataStrength, setDataStrength] = useState(3); // log10(BF)

  // Section 5: Model Weights state
  const [waicA, setWaicA] = useState(120);
  const [waicB, setWaicB] = useState(115);
  const [waicC, setWaicC] = useState(125);

  // ─── Section 3 computations ─────────────────────────────────────────────
  const allModelStats = useMemo(() => {
    return [1, 2, 3, 4, 5].map((deg) => ({
      degree: deg,
      ...computeModelStats(SINE_DATA, deg),
    }));
  }, []);

  const currentStats = useMemo(
    () => allModelStats[polyDegree - 1],
    [allModelStats, polyDegree]
  );

  const bestWaicDegree = useMemo(() => {
    let best = allModelStats[0];
    for (const m of allModelStats) {
      if (m.waic < best.waic) best = m;
    }
    return best.degree;
  }, [allModelStats]);

  const waicBarData = useMemo(
    () =>
      allModelStats.map((m) => ({
        name: `Grad ${m.degree}`,
        WAIC: Math.round(m.waic * 10) / 10,
        LOO: Math.round(m.looIC * 10) / 10,
      })),
    [allModelStats]
  );

  // Combined plot data: data points + fit curve
  const fitPlotData = useMemo(() => {
    const points: { x: number; data: number | null; fit: number | null; trueSine: number | null }[] = [];
    // True sine curve and fitted curve at fine resolution
    for (let i = 0; i <= 100; i++) {
      const x = -1 + (2 * i) / 100;
      const xR = Math.round(x * 1000) / 1000;
      const dataPoint = SINE_DATA.find((d) => Math.abs(d.x - xR) < 0.02);
      points.push({
        x: xR,
        data: dataPoint ? dataPoint.y : null,
        fit: Math.round(polyPredict(currentStats.coeffs, x) * 1000) / 1000,
        trueSine: Math.round(Math.sin(Math.PI * x) * 1000) / 1000,
      });
    }
    return points;
  }, [currentStats]);

  // ─── Section 4 computations ─────────────────────────────────────────────
  const bayesFactorData = useMemo(() => {
    const bf = Math.pow(10, dataStrength);
    const priorH1 = priorOdds / 100;
    const priorH2 = 1 - priorH1;
    const priorRatio = priorH1 / (priorH2 + 1e-10);
    const posteriorRatio = priorRatio * bf;
    const posteriorH1 = posteriorRatio / (1 + posteriorRatio);
    const posteriorH2 = 1 - posteriorH1;
    const jeff = jeffreysLabel(bf);
    return { bf, priorH1, priorH2, posteriorH1, posteriorH2, jeff };
  }, [priorOdds, dataStrength]);

  const bayesBarData = useMemo(
    () => [
      {
        name: "Prior",
        H1: Math.round(bayesFactorData.priorH1 * 100),
        H2: Math.round(bayesFactorData.priorH2 * 100),
      },
      {
        name: "Posterior",
        H1: Math.round(bayesFactorData.posteriorH1 * 100),
        H2: Math.round(bayesFactorData.posteriorH2 * 100),
      },
    ],
    [bayesFactorData]
  );

  // ─── Section 5 computations ─────────────────────────────────────────────
  const stackingWeights = useMemo(
    () => computeStackingWeights([waicA, waicB, waicC]),
    [waicA, waicB, waicC]
  );

  const weightBarData = useMemo(
    () => [
      { name: "Modell A", weight: Math.round(stackingWeights[0] * 1000) / 10, waic: waicA },
      { name: "Modell B", weight: Math.round(stackingWeights[1] * 1000) / 10, waic: waicB },
      { name: "Modell C", weight: Math.round(stackingWeights[2] * 1000) / 10, waic: waicC },
    ],
    [stackingWeights, waicA, waicB, waicC]
  );

  // Bias-Variance tradeoff visualization
  const biasVarianceData = useMemo(() => {
    const points: { complexity: number; bias: number; variance: number; total: number }[] = [];
    for (let c = 1; c <= 10; c++) {
      const bias = 4 / (c * c);
      const variance = 0.05 * Math.exp(0.35 * c);
      points.push({
        complexity: c,
        bias: Math.round(bias * 100) / 100,
        variance: Math.round(variance * 100) / 100,
        total: Math.round((bias + variance) * 100) / 100,
      });
    }
    return points;
  }, []);

  // Jeffreys scale data for table
  const jeffreysScale = [
    { range: "1 – 3.2", log: "0 – 0.5", interpretation: "Kaum erwähnenswert" },
    { range: "3.2 – 10", log: "0.5 – 1", interpretation: "Substanziell" },
    { range: "10 – 31.6", log: "1 – 1.5", interpretation: "Stark" },
    { range: "31.6 – 100", log: "1.5 – 2", interpretation: "Sehr stark" },
    { range: "> 100", log: "> 2", interpretation: "Entscheidend" },
  ];

  return (
    <div className="mx-auto max-w-4xl space-y-8 px-4 py-10 font-sans">
      {/* ─── Header ──────────────────────────────────────────────────────── */}
      <div className="space-y-2">
        <Badge variant="secondary" className="mb-2">
          Lesson 7
        </Badge>
        <h1 className="text-3xl font-bold tracking-tight">
          Bayesian Model Comparison
        </h1>
        <p className="text-muted-foreground text-lg">
          Wie wählt man das beste Modell aus, ohne die Daten zu überanpassen?
          Information Criteria, Bayes-Faktoren und Stacking Weights.
        </p>
      </div>

      <Separator />

      {/* ═══════════════════════════════════════════════════════════════════
          Section 1: Why Compare Models?
          ═══════════════════════════════════════════════════════════════════ */}
      <Card>
        <CardHeader>
          <CardTitle>Why Compare Models?</CardTitle>
          <CardDescription>
            Overfitting, Underfitting und Ockhams Rasiermesser
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <p className="text-sm leading-relaxed">
            In der Bayesianischen Statistik haben wir oft mehrere Modelle, die die
            gleichen Daten erklären könnten. Ein lineares Modell, ein quadratisches,
            ein Polynom fünften Grades — welches sollen wir nehmen?
          </p>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <div className="rounded-lg border border-border p-4">
              <div className="font-semibold text-sm text-red-500 mb-1">Underfitting</div>
              <p className="text-xs text-muted-foreground">
                Das Modell ist zu einfach und erfasst die Struktur der Daten nicht.
                Hoher Bias, niedrige Varianz. Beispiel: Eine Gerade durch sinusförmige Daten.
              </p>
            </div>
            <div className="rounded-lg border border-border p-4">
              <div className="font-semibold text-sm text-green-500 mb-1">Gute Balance</div>
              <p className="text-xs text-muted-foreground">
                Das Modell erfasst die wesentliche Struktur, ohne sich an Rauschen anzupassen.
                Ockhams Rasiermesser: Wähle das einfachste Modell, das die Daten gut erklärt.
              </p>
            </div>
            <div className="rounded-lg border border-border p-4">
              <div className="font-semibold text-sm text-orange-500 mb-1">Overfitting</div>
              <p className="text-xs text-muted-foreground">
                Das Modell lernt das Rauschen mit. Niedriger Bias, hohe Varianz.
                Vorhersagen auf neuen Daten sind schlecht, obwohl der Fit perfekt aussieht.
              </p>
            </div>
          </div>

          <p className="text-sm leading-relaxed">
            Der Bayesianische Ansatz hat einen eingebauten &ldquo;Occam-Effekt&rdquo;: Komplexere
            Modelle haben mehr Parameter und verteilen ihre Prior-Wahrscheinlichkeit über
            einen größeren Parameterraum. Wenn die Daten nur eine einfache Erklärung
            unterstützen, wird das einfache Modell bevorzugt — automatisch durch die
            marginale Likelihood{" "}
            <InlineMath math="p(\mathcal{D} | \mathcal{M})" />.
          </p>

          <BlockMath math="p(\mathcal{D} | \mathcal{M}) = \int p(\mathcal{D} | \theta, \mathcal{M}) \, p(\theta | \mathcal{M}) \, d\theta" />

          <p className="text-sm text-muted-foreground">
            Dieses Integral bestraft automatisch unnötige Komplexität: Mehr Parameter
            bedeuten, dass der Prior über einen größeren Raum verteilt wird, was die
            durchschnittliche Likelihood senkt — es sei denn, die zusätzlichen Parameter
            werden wirklich von den Daten gebraucht.
          </p>
        </CardContent>
      </Card>

      {/* ═══════════════════════════════════════════════════════════════════
          Section 2: Information Criteria
          ═══════════════════════════════════════════════════════════════════ */}
      <Card>
        <CardHeader>
          <CardTitle>Information Criteria</CardTitle>
          <CardDescription>
            WAIC und LOO-CV: Praktische Werkzeuge für den Modellvergleich
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <Tabs defaultValue="waic">
            <TabsList>
              <TabsTrigger value="waic">WAIC</TabsTrigger>
              <TabsTrigger value="loo">LOO-CV</TabsTrigger>
              <TabsTrigger value="bv">Bias-Varianz</TabsTrigger>
            </TabsList>

            <TabsContent value="waic" className="space-y-3 mt-3">
              <p className="text-sm leading-relaxed">
                Das <strong>Widely Applicable Information Criterion (WAIC)</strong> schätzt
                die out-of-sample Vorhersagegenauigkeit eines Modells. Es basiert auf der
                pointwise log-predictive density und einer Korrektur für die effektive
                Anzahl der Parameter:
              </p>
              <BlockMath math="\text{WAIC} = -2 \left( \text{lppd} - p_{\text{WAIC}} \right)" />
              <p className="text-sm leading-relaxed">
                wobei <InlineMath math="\text{lppd}" /> die log pointwise predictive density ist:
              </p>
              <BlockMath math="\text{lppd} = \sum_{i=1}^{n} \log \left( \frac{1}{S} \sum_{s=1}^{S} p(y_i | \theta^s) \right)" />
              <p className="text-sm leading-relaxed">
                und <InlineMath math="p_{\text{WAIC}}" /> die effektive Parameterzahl:
              </p>
              <BlockMath math="p_{\text{WAIC}} = \sum_{i=1}^{n} \text{Var}_{s} \left[ \log p(y_i | \theta^s) \right]" />
              <p className="text-sm text-muted-foreground">
                Niedrigere WAIC-Werte sind besser. WAIC ist dem AIC ähnlich, nutzt aber
                die vollständige Posterior-Verteilung statt nur den MLE.
              </p>
            </TabsContent>

            <TabsContent value="loo" className="space-y-3 mt-3">
              <p className="text-sm leading-relaxed">
                <strong>Leave-One-Out Cross-Validation (LOO-CV)</strong> schätzt die
                Vorhersagequalität, indem jeder Datenpunkt einmal ausgelassen und die
                Vorhersage mit dem restlichen Datensatz berechnet wird:
              </p>
              <BlockMath math="\text{LOO} = -2 \sum_{i=1}^{n} \log p(y_i | y_{-i})" />
              <p className="text-sm leading-relaxed">
                In der Praxis wird LOO effizient mit{" "}
                <strong>Pareto-Smoothed Importance Sampling (PSIS)</strong> berechnet,
                ohne das Modell n-mal neu fitten zu müssen:
              </p>
              <BlockMath math="p(y_i | y_{-i}) \approx \frac{1}{\frac{1}{S} \sum_{s=1}^{S} \frac{1}{p(y_i | \theta^s)}}" />
              <p className="text-sm text-muted-foreground">
                LOO-CV ist oft numerisch stabiler als WAIC und wird von ArviZ als
                Standardmethode empfohlen. Der <InlineMath math="\hat{k}" />-Diagnostikwert
                zeigt an, ob die PSIS-Approximation zuverlässig ist.
              </p>
            </TabsContent>

            <TabsContent value="bv" className="space-y-3 mt-3">
              <p className="text-sm leading-relaxed">
                Der Bias-Varianz-Tradeoff zeigt, warum weder zu einfache noch zu komplexe
                Modelle optimal sind. WAIC und LOO schätzen genau diesen Kompromiss:
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={biasVarianceData}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
                    <XAxis
                      dataKey="complexity"
                      label={{ value: "Modellkomplexität", position: "insideBottom", offset: -5, fontSize: 12 }}
                      tickFormatter={(v: any) => `${v}`}
                    />
                    <YAxis tickFormatter={(v: any) => v.toFixed(1)} />
                    <Tooltip
                      formatter={(value: any) => (typeof value === "number" ? value.toFixed(2) : value)}
                      labelFormatter={(label: any) => `Komplexität: ${label}`}
                    />
                    <Legend />
                    <Area
                      type="monotone"
                      dataKey="bias"
                      stackId="1"
                      stroke="#ef4444"
                      fill="#ef4444"
                      fillOpacity={0.3}
                      name="Bias²"
                      isAnimationActive={false}
                    />
                    <Area
                      type="monotone"
                      dataKey="variance"
                      stackId="1"
                      stroke="#3b82f6"
                      fill="#3b82f6"
                      fillOpacity={0.3}
                      name="Varianz"
                      isAnimationActive={false}
                    />
                    <Area
                      type="monotone"
                      dataKey="total"
                      stroke="#a855f7"
                      fill="none"
                      strokeDasharray="5 5"
                      name="Gesamtfehler"
                      isAnimationActive={false}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
              <p className="text-sm text-muted-foreground">
                Das Minimum des Gesamtfehlers markiert die optimale Modellkomplexität —
                genau das versuchen WAIC und LOO-CV zu schätzen.
              </p>
            </TabsContent>
          </Tabs>
        </CardContent>
      </Card>

      {/* ═══════════════════════════════════════════════════════════════════
          Section 3: Interactive WAIC Calculator
          ═══════════════════════════════════════════════════════════════════ */}
      <Card>
        <CardHeader>
          <CardTitle>Interactive: WAIC Calculator</CardTitle>
          <CardDescription>
            Passe den Polynomgrad an und beobachte, wie WAIC und LOO reagieren
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-5">
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-sm font-medium">
                Polynomgrad: <Badge variant="outline">{polyDegree}</Badge>
              </span>
              <span className="text-xs text-muted-foreground">
                {polyDegree === 1 && "Linear — möglicherweise Underfitting"}
                {polyDegree === 2 && "Quadratisch — einfache Kurve"}
                {polyDegree === 3 && "Kubisch — flexible Kurve"}
                {polyDegree === 4 && "Quartisch — sehr flexibel"}
                {polyDegree === 5 && "Quintisch — Overfitting-Gefahr"}
              </span>
            </div>
            <Slider
              min={1}
              max={5}
              step={1}
              value={[polyDegree]}
              onValueChange={(v: any) => setPolyDegree(v[0])}
            />
          </div>

          {/* Fit Visualization */}
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={fitPlotData}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
                <XAxis
                  dataKey="x"
                  tickFormatter={(v: any) => Number(v).toFixed(1)}
                />
                <YAxis tickFormatter={(v: any) => Number(v).toFixed(1)} />
                <Tooltip
                  formatter={(value: any) =>
                    value !== null ? Number(value).toFixed(3) : "—"
                  }
                  labelFormatter={(label: any) => `x = ${Number(label).toFixed(2)}`}
                />
                <Legend />
                <Area
                  type="monotone"
                  dataKey="trueSine"
                  stroke="#94a3b8"
                  fill="none"
                  strokeDasharray="4 4"
                  name="Wahrer Sinus"
                  isAnimationActive={false}
                  connectNulls
                />
                <Area
                  type="monotone"
                  dataKey="fit"
                  stroke="#3b82f6"
                  fill="#3b82f6"
                  fillOpacity={0.1}
                  name={`Polynom Grad ${polyDegree}`}
                  isAnimationActive={false}
                  connectNulls
                />
                <Area
                  type="monotone"
                  dataKey="data"
                  stroke="#f97316"
                  fill="none"
                  strokeWidth={0}
                  dot={{ r: 3, fill: "#f97316" }}
                  name="Datenpunkte"
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          {/* Metrics */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <div className="rounded-lg border border-border p-3 text-center">
              <div className="text-xs text-muted-foreground">WAIC</div>
              <div className="text-lg font-bold">
                {currentStats.waic.toFixed(1)}
              </div>
            </div>
            <div className="rounded-lg border border-border p-3 text-center">
              <div className="text-xs text-muted-foreground">LOO-IC</div>
              <div className="text-lg font-bold">
                {currentStats.looIC.toFixed(1)}
              </div>
            </div>
            <div className="rounded-lg border border-border p-3 text-center">
              <div className="text-xs text-muted-foreground">Parameter (k)</div>
              <div className="text-lg font-bold">{currentStats.k}</div>
            </div>
            <div className="rounded-lg border border-border p-3 text-center">
              <div className="text-xs text-muted-foreground">
                <InlineMath math="\hat{\sigma}" />
              </div>
              <div className="text-lg font-bold">
                {currentStats.sigmaHat.toFixed(3)}
              </div>
            </div>
          </div>

          {/* WAIC comparison bar chart */}
          <div>
            <p className="text-sm font-medium mb-2">
              Vergleich aller Polynomgrade:
            </p>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={waicBarData}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
                  <XAxis dataKey="name" tickFormatter={(v: any) => v} />
                  <YAxis tickFormatter={(v: any) => Number(v).toFixed(0)} />
                  <Tooltip
                    formatter={(value: any) => Number(value).toFixed(1)}
                    labelFormatter={(label: any) => `${label}`}
                  />
                  <Legend />
                  <Bar
                    dataKey="WAIC"
                    fill="#3b82f6"
                    name="WAIC"
                    isAnimationActive={false}
                  />
                  <Bar
                    dataKey="LOO"
                    fill="#a855f7"
                    name="LOO-IC"
                    isAnimationActive={false}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-lg bg-green-500/10 border border-green-500/20 p-3">
            <p className="text-sm">
              <strong>WAIC bevorzugt: Grad {bestWaicDegree}</strong> — Dieses Modell
              bietet den besten Kompromiss zwischen Datenanpassung und
              Modellkomplexität. Niedrigere Information-Criterion-Werte bedeuten
              bessere erwartete out-of-sample Vorhersagen.
            </p>
          </div>
        </CardContent>
      </Card>

      {/* ═══════════════════════════════════════════════════════════════════
          Section 4: Bayes Factors
          ═══════════════════════════════════════════════════════════════════ */}
      <Card>
        <CardHeader>
          <CardTitle>Bayes Factors</CardTitle>
          <CardDescription>
            Direkte Evidenzbewertung für konkurrierende Hypothesen
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <p className="text-sm leading-relaxed">
            Der <strong>Bayes-Faktor</strong> quantifiziert die relative Evidenz der
            Daten für eine Hypothese gegenüber einer anderen. Er ist das Verhältnis der
            marginalen Likelihoods:
          </p>
          <BlockMath math="BF_{12} = \frac{p(\mathcal{D} | \mathcal{M}_1)}{p(\mathcal{D} | \mathcal{M}_2)}" />
          <p className="text-sm leading-relaxed">
            Der Bayes-Faktor aktualisiert die Prior Odds zu den Posterior Odds:
          </p>
          <BlockMath math="\underbrace{\frac{p(\mathcal{M}_1 | \mathcal{D})}{p(\mathcal{M}_2 | \mathcal{D})}}_{\text{Posterior Odds}} = \underbrace{BF_{12}}_{\text{Bayes-Faktor}} \times \underbrace{\frac{p(\mathcal{M}_1)}{p(\mathcal{M}_2)}}_{\text{Prior Odds}}" />

          <Separator />

          <p className="text-sm font-medium">Jeffreys-Skala zur Interpretation:</p>
          <div className="grid grid-cols-1 gap-1.5">
            {jeffreysScale.map((row, i) => (
              <div
                key={i}
                className="flex items-center justify-between rounded border border-border px-3 py-1.5 text-xs"
              >
                <span>
                  <InlineMath math={`BF = ${row.range}`} />
                </span>
                <span className="text-muted-foreground">
                  log₁₀: {row.log}
                </span>
                <Badge variant="secondary">{row.interpretation}</Badge>
              </div>
            ))}
          </div>

          <Separator />

          <p className="text-sm font-medium">
            Interaktiv: Wie beeinflussen Prior Odds und Daten die Posterior?
          </p>

          <div className="space-y-3">
            <div className="space-y-1">
              <div className="flex justify-between text-sm">
                <span>Prior-Wahrscheinlichkeit für H₁:</span>
                <Badge variant="outline">{priorOdds}%</Badge>
              </div>
              <Slider
                min={5}
                max={95}
                step={5}
                value={[priorOdds]}
                onValueChange={(v: any) => setPriorOdds(v[0])}
              />
            </div>
            <div className="space-y-1">
              <div className="flex justify-between text-sm">
                <span>
                  Datenstärke (log₁₀ BF):
                </span>
                <Badge variant="outline">
                  {dataStrength > 0 ? "+" : ""}
                  {dataStrength.toFixed(1)} → BF = {Math.pow(10, dataStrength).toFixed(1)}
                </Badge>
              </div>
              <Slider
                min={-3}
                max={3}
                step={0.1}
                value={[dataStrength]}
                onValueChange={(v: any) => setDataStrength(v[0])}
              />
              <div className="flex justify-between text-xs text-muted-foreground">
                <span>← Evidenz für H₂</span>
                <span>Evidenz für H₁ →</span>
              </div>
            </div>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={bayesBarData} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
                <XAxis
                  type="number"
                  domain={[0, 100]}
                  tickFormatter={(v: any) => `${v}%`}
                />
                <YAxis
                  type="category"
                  dataKey="name"
                  tickFormatter={(v: any) => v}
                  width={70}
                />
                <Tooltip
                  formatter={(value: any) => `${value}%`}
                  labelFormatter={(label: any) => `${label}`}
                />
                <Legend />
                <Bar
                  dataKey="H1"
                  stackId="a"
                  fill="#3b82f6"
                  name="H₁"
                  isAnimationActive={false}
                />
                <Bar
                  dataKey="H2"
                  stackId="a"
                  fill="#f97316"
                  name="H₂"
                  isAnimationActive={false}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="rounded-lg border border-border p-3">
            <p className="text-sm">
              <strong>Interpretation:</strong>{" "}
              <span className={bayesFactorData.jeff.color}>
                {bayesFactorData.jeff.label}
              </span>{" "}
              — Bei einem Bayes-Faktor von{" "}
              <InlineMath math={`BF_{12} = ${bayesFactorData.bf.toFixed(1)}`} /> und
              Prior Odds von {priorOdds}:{100 - priorOdds} ergibt sich eine
              Posterior-Wahrscheinlichkeit von{" "}
              <strong>{(bayesFactorData.posteriorH1 * 100).toFixed(1)}%</strong> für H₁.
            </p>
          </div>
        </CardContent>
      </Card>

      {/* ═══════════════════════════════════════════════════════════════════
          Section 5: Model Weights
          ═══════════════════════════════════════════════════════════════════ */}
      <Card>
        <CardHeader>
          <CardTitle>Interactive: Model Weights</CardTitle>
          <CardDescription>
            Pseudo-BMA Stacking Weights basierend auf WAIC-Werten
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <p className="text-sm leading-relaxed">
            Statt nur das &ldquo;beste&rdquo; Modell auszuwählen, können wir die Vorhersagen
            mehrerer Modelle gewichten. <strong>Stacking Weights</strong> basieren auf den
            Information-Criterion-Werten und geben an, wie viel jedes Modell zur
            endgültigen Vorhersage beitragen sollte:
          </p>
          <BlockMath math="w_i = \frac{\exp\left(-\frac{1}{2} \Delta_i\right)}{\sum_j \exp\left(-\frac{1}{2} \Delta_j\right)}, \quad \Delta_i = \text{WAIC}_i - \text{WAIC}_{\min}" />

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <div className="space-y-1">
              <div className="flex justify-between text-sm">
                <span>Modell A (WAIC):</span>
                <Badge variant="outline">{waicA}</Badge>
              </div>
              <Slider
                min={80}
                max={180}
                step={1}
                value={[waicA]}
                onValueChange={(v: any) => setWaicA(v[0])}
              />
            </div>
            <div className="space-y-1">
              <div className="flex justify-between text-sm">
                <span>Modell B (WAIC):</span>
                <Badge variant="outline">{waicB}</Badge>
              </div>
              <Slider
                min={80}
                max={180}
                step={1}
                value={[waicB]}
                onValueChange={(v: any) => setWaicB(v[0])}
              />
            </div>
            <div className="space-y-1">
              <div className="flex justify-between text-sm">
                <span>Modell C (WAIC):</span>
                <Badge variant="outline">{waicC}</Badge>
              </div>
              <Slider
                min={80}
                max={180}
                step={1}
                value={[waicC]}
                onValueChange={(v: any) => setWaicC(v[0])}
              />
            </div>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={weightBarData}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
                <XAxis dataKey="name" tickFormatter={(v: any) => v} />
                <YAxis
                  domain={[0, 100]}
                  tickFormatter={(v: any) => `${v}%`}
                />
                <Tooltip
                  formatter={(value: any, name: any) =>
                    name === "weight" ? `${value}%` : value
                  }
                  labelFormatter={(label: any) => `${label}`}
                />
                <Bar
                  dataKey="weight"
                  fill="#3b82f6"
                  name="Gewicht"
                  isAnimationActive={false}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="grid grid-cols-3 gap-3">
            {weightBarData.map((m, i) => (
              <div
                key={i}
                className="rounded-lg border border-border p-3 text-center"
              >
                <div className="text-xs text-muted-foreground">{m.name}</div>
                <div className="text-lg font-bold">{m.weight}%</div>
                <div className="text-xs text-muted-foreground">
                  WAIC: {m.waic}
                </div>
              </div>
            ))}
          </div>

          <p className="text-sm text-muted-foreground">
            Beobachte: Das Modell mit dem niedrigsten WAIC bekommt das größte Gewicht.
            Wenn zwei Modelle ähnliche WAIC-Werte haben, teilen sie sich das Gewicht.
            Bei großen Unterschieden dominiert ein Modell fast vollständig — die
            exponentielle Skalierung macht den Unterschied sehr deutlich.
          </p>
        </CardContent>
      </Card>

      {/* ═══════════════════════════════════════════════════════════════════
          Section 6: PyMC Code
          ═══════════════════════════════════════════════════════════════════ */}
      <Card>
        <CardHeader>
          <CardTitle>PyMC Code</CardTitle>
          <CardDescription>
            Modellvergleich mit PyMC und ArviZ in der Praxis
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <Tabs defaultValue="compare">
            <TabsList>
              <TabsTrigger value="compare">pm.compare</TabsTrigger>
              <TabsTrigger value="arviz">az.compare</TabsTrigger>
              <TabsTrigger value="plot">az.plot_compare</TabsTrigger>
            </TabsList>

            <TabsContent value="compare" className="mt-3">
              <pre className="rounded-lg bg-muted p-4 text-xs overflow-x-auto">
                <code>{`import pymc as pm
import numpy as np

# Daten
x = np.linspace(-1, 1, 30)
y = np.sin(np.pi * x) + np.random.normal(0, 0.35, 30)

# Modell 1: Linear
with pm.Model() as linear_model:
    alpha = pm.Normal("alpha", mu=0, sigma=5)
    beta = pm.Normal("beta", mu=0, sigma=5)
    sigma = pm.HalfNormal("sigma", sigma=2)
    mu = alpha + beta * x
    likelihood = pm.Normal("y", mu=mu, sigma=sigma, observed=y)
    trace_linear = pm.sample(2000, return_inferencedata=True)

# Modell 2: Quadratisch
with pm.Model() as quad_model:
    alpha = pm.Normal("alpha", mu=0, sigma=5)
    beta1 = pm.Normal("beta1", mu=0, sigma=5)
    beta2 = pm.Normal("beta2", mu=0, sigma=5)
    sigma = pm.HalfNormal("sigma", sigma=2)
    mu = alpha + beta1 * x + beta2 * x**2
    likelihood = pm.Normal("y", mu=mu, sigma=sigma, observed=y)
    trace_quad = pm.sample(2000, return_inferencedata=True)

# Modell 3: Kubisch
with pm.Model() as cubic_model:
    alpha = pm.Normal("alpha", mu=0, sigma=5)
    beta1 = pm.Normal("beta1", mu=0, sigma=5)
    beta2 = pm.Normal("beta2", mu=0, sigma=5)
    beta3 = pm.Normal("beta3", mu=0, sigma=5)
    sigma = pm.HalfNormal("sigma", sigma=2)
    mu = alpha + beta1 * x + beta2 * x**2 + beta3 * x**3
    likelihood = pm.Normal("y", mu=mu, sigma=sigma, observed=y)
    trace_cubic = pm.sample(2000, return_inferencedata=True)`}</code>
              </pre>
              <p className="text-sm text-muted-foreground mt-2">
                Definiere mehrere Modelle mit unterschiedlicher Komplexität. Jedes Modell
                wird separat gesampelt und liefert eine eigene InferenceData-Struktur.
              </p>
            </TabsContent>

            <TabsContent value="arviz" className="mt-3">
              <pre className="rounded-lg bg-muted p-4 text-xs overflow-x-auto">
                <code>{`import arviz as az

# WAIC berechnen
waic_linear = az.waic(trace_linear, linear_model)
waic_quad = az.waic(trace_quad, quad_model)
waic_cubic = az.waic(trace_cubic, cubic_model)

# LOO-CV berechnen
loo_linear = az.loo(trace_linear, linear_model)
loo_quad = az.loo(trace_quad, quad_model)
loo_cubic = az.loo(trace_cubic, cubic_model)

# Vergleichstabelle erstellen
comparison = az.compare(
    {
        "Linear": trace_linear,
        "Quadratisch": trace_quad,
        "Kubisch": trace_cubic,
    },
    ic="loo",  # oder ic="waic"
    method="stacking",  # stacking weights
)

print(comparison)
# Ausgabe:
#              rank  loo    p_loo  d_loo  weight  se     dse    ...
# Kubisch      0    -15.2  3.1    0.0    0.72    2.3    0.0
# Quadratisch  1    -13.8  2.2    1.4    0.28    2.1    1.2
# Linear       2    -8.5   1.1    6.7    0.00    1.8    2.8`}</code>
              </pre>
              <p className="text-sm text-muted-foreground mt-2">
                <InlineMath math="\texttt{az.compare()}" /> erstellt eine sortierte Tabelle
                mit Rängen, IC-Werten, effektiven Parametern, Differenzen zum besten Modell
                und Stacking Weights. Die <InlineMath math="\texttt{method}" />-Option
                steuert die Gewichtungsberechnung.
              </p>
            </TabsContent>

            <TabsContent value="plot" className="mt-3">
              <pre className="rounded-lg bg-muted p-4 text-xs overflow-x-auto">
                <code>{`# Visueller Vergleich
az.plot_compare(comparison, insample_dev=False)

# Alternativen:
# az.plot_elpd({"Linear": trace_linear, "Kubisch": trace_cubic})
# → Pointwise-Vergleich der ELPD-Differenzen

# WAIC-spezifischer Plot
comparison_waic = az.compare(
    {
        "Linear": trace_linear,
        "Quadratisch": trace_quad,
        "Kubisch": trace_cubic,
    },
    ic="waic",
)
az.plot_compare(comparison_waic)

# Pareto-k Diagnostik für LOO
az.plot_khat(loo_cubic)
# → Zeigt k-Werte für jeden Datenpunkt
# k < 0.5: gut, 0.5-0.7: ok, > 0.7: problematisch`}</code>
              </pre>
              <p className="text-sm text-muted-foreground mt-2">
                <InlineMath math="\texttt{az.plot\_compare()}" /> zeigt die IC-Werte mit
                Standardfehlern als Forest Plot. Überlappende Fehlerbalken deuten darauf
                hin, dass Modelle nicht klar unterscheidbar sind.{" "}
                <InlineMath math="\texttt{az.plot\_khat()}" /> ist essenziell zur
                Überprüfung der LOO-Zuverlässigkeit.
              </p>
            </TabsContent>
          </Tabs>
        </CardContent>
      </Card>

      {/* ═══════════════════════════════════════════════════════════════════
          Section 7: Key Takeaways
          ═══════════════════════════════════════════════════════════════════ */}
      <Card>
        <CardHeader>
          <CardTitle>Key Takeaways</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {[
              {
                title: "Occam's Razor eingebaut",
                desc: "Bayesianische Modellvergleiche bestrafen Komplexität automatisch durch die marginale Likelihood — einfachere Modelle werden bevorzugt, sofern sie die Daten gut erklären.",
              },
              {
                title: "WAIC & LOO schätzen Vorhersagekraft",
                desc: "Information Criteria approximieren die out-of-sample Vorhersagequalität, ohne neue Daten zu benötigen. Niedrigere Werte sind besser.",
              },
              {
                title: "LOO-CV ist oft stabiler",
                desc: "PSIS-LOO ist numerisch robuster als WAIC und wird von ArviZ als Standard empfohlen. Der k-hat-Diagnostikwert warnt bei unzuverlässigen Schätzungen.",
              },
              {
                title: "Bayes-Faktoren für Hypothesentests",
                desc: "Der Bayes-Faktor quantifiziert die relative Evidenz direkt — aber Vorsicht: Er ist sensitiv gegenüber der Prior-Wahl und dem Prior-Vorhersagebereich.",
              },
              {
                title: "Stacking statt Auswahl",
                desc: "Statt ein einzelnes 'bestes' Modell zu wählen, kombinieren Stacking Weights die Vorhersagen mehrerer Modelle gewichtet — oft besser als jedes Einzelmodell.",
              },
              {
                title: "az.compare() macht's einfach",
                desc: "PyMC und ArviZ bieten mit az.compare() und az.plot_compare() leistungsstarke Werkzeuge, die den gesamten Vergleichsworkflow in wenigen Zeilen ermöglichen.",
              },
            ].map((item, i) => (
              <div
                key={i}
                className="flex items-start gap-3 rounded-lg border border-border p-3"
              >
                <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-blue-500/10 text-blue-500 text-xs font-bold">
                  {i + 1}
                </div>
                <div>
                  <div className="font-semibold text-sm">{item.title}</div>
                  <div className="text-xs text-muted-foreground mt-0.5">
                    {item.desc}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>

      {/* Navigation */}
      <div className="flex items-center justify-between text-sm">
        <a
          href="/lessons/6-linear-regression"
          className="text-muted-foreground hover:text-foreground transition-colors"
        >
          &larr; Lesson 6: Linear Regression
        </a>
        <a
          href="/lessons/8-model-checking"
          className="text-muted-foreground hover:text-foreground transition-colors"
        >
          Lesson 8: Model Checking &rarr;
        </a>
      </div>
    </div>
  );
}
