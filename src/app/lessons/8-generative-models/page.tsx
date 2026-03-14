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
  LineChart,
  Line,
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
  return function next(): number {
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function boxMullerNormal(rng: () => number): number {
  const u1 = rng();
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1 + 1e-10)) * Math.cos(2 * Math.PI * u2);
}

function normalSample(rng: () => number, mu: number, sigma: number): number {
  return mu + sigma * boxMullerNormal(rng);
}

function halfNormalSample(rng: () => number, sigma: number): number {
  return Math.abs(boxMullerNormal(rng)) * sigma;
}

// ─── Density helpers ────────────────────────────────────────────────────────

function normalPdf(x: number, mu: number, sigma: number): number {
  const z = (x - mu) / sigma;
  return Math.exp(-0.5 * z * z) / (sigma * Math.sqrt(2 * Math.PI));
}

function buildHistogram(
  data: number[],
  bins: number,
  min: number,
  max: number
): { x: number; count: number }[] {
  const width = (max - min) / bins;
  const counts = new Array(bins).fill(0);
  for (const v of data) {
    const idx = Math.min(Math.floor((v - min) / width), bins - 1);
    if (idx >= 0 && idx < bins) counts[idx]++;
  }
  return counts.map((c: number, i: number) => ({
    x: Math.round((min + (i + 0.5) * width) * 100) / 100,
    count: c,
  }));
}

// ─── Generate "observed" data with slight skew ──────────────────────────────

function generateObservedData(seed: number): number[] {
  const rng = mulberry32(seed);
  const data: number[] = [];
  for (let i = 0; i < 80; i++) {
    // True DGP: mixture that creates right-skew
    const u = rng();
    if (u < 0.7) {
      data.push(5 + boxMullerNormal(rng) * 1.5);
    } else {
      data.push(7 + Math.abs(boxMullerNormal(rng)) * 2.0);
    }
  }
  return data;
}

const OBSERVED_DATA = generateObservedData(123);
const OBS_MEAN = OBSERVED_DATA.reduce((a, b) => a + b, 0) / OBSERVED_DATA.length;
const OBS_STD = Math.sqrt(
  OBSERVED_DATA.reduce((a, b) => a + (b - OBS_MEAN) ** 2, 0) /
    (OBSERVED_DATA.length - 1)
);

// ─── LOO-PIT simulation data ────────────────────────────────────────────────

function generateLooPitData(
  seed: number,
  wellCalibrated: boolean
): { x: number; count: number }[] {
  const rng = mulberry32(seed);
  const pitValues: number[] = [];
  for (let i = 0; i < 200; i++) {
    if (wellCalibrated) {
      pitValues.push(rng());
    } else {
      // U-shaped: model is too narrow
      const v = rng();
      pitValues.push(v < 0.5 ? v * v : 1 - (1 - v) * (1 - v));
    }
  }
  return buildHistogram(pitValues, 10, 0, 1);
}

// ─── Component ──────────────────────────────────────────────────────────────

export default function Lesson8GenerativeModels() {
  // Prior Predictive controls
  const [priorMuMean, setPriorMuMean] = useState(0);
  const [priorMuSd, setPriorMuSd] = useState(10);
  const [priorSigmaScale, setPriorSigmaScale] = useState(5);
  const [priorSeed, setPriorSeed] = useState(1);

  // Posterior Predictive controls
  const [postTab, setPostTab] = useState("overlay");

  // LOO-PIT toggle
  const [looPitCalibrated, setLooPitCalibrated] = useState(true);

  // ── Prior Predictive datasets ───────────────────────────────────────────

  const priorPredictiveData = useMemo(() => {
    const datasets: { x: number; density: number; dataset: number }[][] = [];
    const nDatasets = 8;
    const nPerDataset = 50;

    for (let d = 0; d < nDatasets; d++) {
      const rng = mulberry32(priorSeed * 1000 + d * 137);
      // Draw parameters from prior
      const mu = normalSample(rng, priorMuMean, priorMuSd);
      const sigma = halfNormalSample(rng, priorSigmaScale);
      const sigmaFinal = Math.max(sigma, 0.01);

      // Draw data from likelihood
      const samples: number[] = [];
      for (let i = 0; i < nPerDataset; i++) {
        samples.push(normalSample(rng, mu, sigmaFinal));
      }

      // Build density curve
      const sMin = Math.min(...samples) - 1;
      const sMax = Math.max(...samples) + 1;
      const points: { x: number; density: number; dataset: number }[] = [];
      const nPoints = 60;
      for (let i = 0; i < nPoints; i++) {
        const x = sMin + ((sMax - sMin) * i) / (nPoints - 1);
        points.push({
          x: Math.round(x * 100) / 100,
          density: Math.round(normalPdf(x, mu, sigmaFinal) * 1000) / 1000,
          dataset: d,
        });
      }
      datasets.push(points);
    }
    return datasets;
  }, [priorMuMean, priorMuSd, priorSigmaScale, priorSeed]);

  // ── Prior Predictive histogram (combined) ─────────────────────────────

  const priorPredHistogram = useMemo(() => {
    const allSamples: number[] = [];
    const nDatasets = 20;
    const nPerDataset = 100;

    for (let d = 0; d < nDatasets; d++) {
      const rng = mulberry32(priorSeed * 2000 + d * 251);
      const mu = normalSample(rng, priorMuMean, priorMuSd);
      const sigma = Math.max(halfNormalSample(rng, priorSigmaScale), 0.01);
      for (let i = 0; i < nPerDataset; i++) {
        allSamples.push(normalSample(rng, mu, sigma));
      }
    }

    // Clip to reasonable range for display
    const clipped = allSamples.filter((v) => v > -50 && v < 50);
    const min = Math.min(...clipped);
    const max = Math.max(...clipped);
    return buildHistogram(clipped, 30, min, max);
  }, [priorMuMean, priorMuSd, priorSigmaScale, priorSeed]);

  // ── Posterior Predictive data ─────────────────────────────────────────

  const posteriorPredictiveData = useMemo(() => {
    // Simple conjugate posterior: Normal likelihood, Normal prior on mu
    const priorMu0 = 5;
    const priorSigma0 = 2;
    const n = OBSERVED_DATA.length;
    const knownSigma = OBS_STD;

    const postPrecision = 1 / (priorSigma0 * priorSigma0) + n / (knownSigma * knownSigma);
    const postMu =
      (priorMu0 / (priorSigma0 * priorSigma0) + (n * OBS_MEAN) / (knownSigma * knownSigma)) /
      postPrecision;
    const postSigma = 1 / Math.sqrt(postPrecision);

    // Generate posterior predictive samples
    const lines: { x: number; [key: string]: number }[] = [];
    const xMin = 0;
    const xMax = 14;
    const nPts = 70;
    for (let i = 0; i < nPts; i++) {
      const x = xMin + ((xMax - xMin) * i) / (nPts - 1);
      const pt: { x: number; [key: string]: number } = {
        x: Math.round(x * 100) / 100,
      };
      // Multiple posterior predictive draws
      for (let d = 0; d < 12; d++) {
        const rng = mulberry32(777 + d * 53);
        const muDraw = normalSample(rng, postMu, postSigma);
        const sigmaDraw = knownSigma; // fixed for simplicity
        pt[`pp${d}`] = Math.round(normalPdf(x, muDraw, sigmaDraw) * 1000) / 1000;
      }
      lines.push(pt);
    }
    return lines;
  }, []);

  // ── Observed histogram ────────────────────────────────────────────────

  const observedHistogram = useMemo(() => {
    return buildHistogram(OBSERVED_DATA, 20, 0, 14);
  }, []);

  // ── Posterior predictive histogram overlay ────────────────────────────

  const ppcHistogramData = useMemo(() => {
    const xMin = 0;
    const xMax = 14;
    const bins = 20;
    const width = (xMax - xMin) / bins;

    // Observed histogram
    const obsCounts = new Array(bins).fill(0);
    for (const v of OBSERVED_DATA) {
      const idx = Math.min(Math.floor((v - xMin) / width), bins - 1);
      if (idx >= 0 && idx < bins) obsCounts[idx]++;
    }

    // Average posterior predictive histogram
    const nRep = 50;
    const ppCounts = new Array(bins).fill(0);
    for (let r = 0; r < nRep; r++) {
      const rng = mulberry32(5000 + r * 31);
      const postMu = OBS_MEAN + boxMullerNormal(rng) * 0.3;
      const postSigma = OBS_STD;
      for (let i = 0; i < OBSERVED_DATA.length; i++) {
        const v = normalSample(rng, postMu, postSigma);
        const idx = Math.min(Math.floor((v - xMin) / width), bins - 1);
        if (idx >= 0 && idx < bins) ppCounts[idx]++;
      }
    }

    return obsCounts.map((c: number, i: number) => ({
      x: Math.round((xMin + (i + 0.5) * width) * 100) / 100,
      observed: c,
      predicted: Math.round(ppCounts[i] / nRep),
    }));
  }, []);

  // ── LOO-PIT data ─────────────────────────────────────────────────────

  const looPitData = useMemo(() => {
    return generateLooPitData(42, looPitCalibrated);
  }, [looPitCalibrated]);

  // ── Handlers ──────────────────────────────────────────────────────────

  const handleNewPriorSample = useCallback(() => {
    setPriorSeed((s) => s + 1);
  }, []);

  // ── Render ────────────────────────────────────────────────────────────

  const ppColors = [
    "#8884d8", "#82ca9d", "#ffc658", "#ff7300", "#a4de6c",
    "#d0ed57", "#8dd1e1", "#83a6ed", "#8884d8", "#82ca9d",
    "#ffc658", "#ff7300",
  ];

  return (
    <div className="max-w-4xl mx-auto px-4 py-12 font-sans space-y-10">
      {/* ═══════════════════════════════════════════════════════════════════ */}
      {/* Header */}
      {/* ═══════════════════════════════════════════════════════════════════ */}
      <div className="space-y-2">
        <Badge variant="outline" className="mb-2">
          Lesson 8
        </Badge>
        <h1 className="text-4xl font-bold tracking-tight">
          Generative Models &amp; Predictive Checks
        </h1>
        <p className="text-lg text-muted-foreground">
          Vorwärts-Simulation, Prior/Posterior Predictive Checks und
          Modelldiagnostik mit PyMC.
        </p>
      </div>

      <Separator />

      {/* ═══════════════════════════════════════════════════════════════════ */}
      {/* 1. Think Generatively */}
      {/* ═══════════════════════════════════════════════════════════════════ */}
      <Card>
        <CardHeader>
          <CardTitle>1. Think Generatively</CardTitle>
          <CardDescription>
            Vorwärts denken: Parameter → Daten
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <p>
            Ein generatives Modell beschreibt, <strong>wie Daten entstehen
            könnten</strong>. Statt direkt zu fragen{" "}
            <em>&ldquo;Welche Parameter passen zu meinen Daten?&rdquo;</em>{" "}
            drehen wir die Frage um:
          </p>
          <BlockMath math="\theta \sim p(\theta) \quad\Longrightarrow\quad y \sim p(y \mid \theta)" />
          <p>
            Wir ziehen zuerst Parameter aus dem Prior und simulieren dann
            Daten aus der Likelihood. Dieses <strong>Vorwärts-Simulieren</strong>{" "}
            hat mehrere Vorteile:
          </p>
          <ul className="list-disc list-inside space-y-2 ml-4">
            <li>
              <strong>Modellverständnis:</strong> Du verstehst, welche Art
              von Daten dein Modell überhaupt erzeugen kann.
            </li>
            <li>
              <strong>Prior-Überprüfung:</strong> Sind die Priors sinnvoll?
              Erzeugen sie plausible Datensätze?
            </li>
            <li>
              <strong>Debugging:</strong> Wenn die simulierten Daten absurd
              aussehen, stimmt etwas am Modell nicht.
            </li>
            <li>
              <strong>Kommunikation:</strong> Generative Modelle lassen sich
              leicht erklären und visualisieren.
            </li>
          </ul>
          <div className="bg-muted/50 rounded-lg p-4 mt-4">
            <p className="text-sm">
              <strong>Kernidee:</strong> Bevor du ein Modell an Daten
              anpasst, simuliere Daten aus dem Modell. Wenn die simulierten
              Daten völlig unrealistisch sind, musst du dein Modell oder
              deine Priors überdenken.
            </p>
          </div>
        </CardContent>
      </Card>

      {/* ═══════════════════════════════════════════════════════════════════ */}
      {/* 2. Prior Predictive Checks */}
      {/* ═══════════════════════════════════════════════════════════════════ */}
      <Card>
        <CardHeader>
          <CardTitle>2. Prior Predictive Checks</CardTitle>
          <CardDescription>
            Daten aus dem Prior generieren — noch vor dem Fitten
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <p>
            Beim <strong>Prior Predictive Check</strong> generierst du
            Datensätze, indem du:
          </p>
          <ol className="list-decimal list-inside space-y-2 ml-4">
            <li>
              Parameter <InlineMath math="\theta" /> aus dem Prior{" "}
              <InlineMath math="p(\theta)" /> ziehst.
            </li>
            <li>
              Für jedes gezogene <InlineMath math="\theta" /> einen
              kompletten Datensatz{" "}
              <InlineMath math="y^{rep} \sim p(y \mid \theta)" /> simulierst.
            </li>
          </ol>
          <BlockMath math="y^{rep} \sim \int p(y \mid \theta)\, p(\theta)\, d\theta = p(y)" />
          <p>
            Die Verteilung <InlineMath math="p(y)" /> heißt{" "}
            <strong>Prior Predictive Distribution</strong>. Die zentrale
            Frage ist:
          </p>
          <div className="bg-blue-50 dark:bg-blue-950/30 rounded-lg p-4 border border-blue-200 dark:border-blue-800">
            <p className="font-medium">
              Sehen die aus dem Prior generierten Daten plausibel aus? Liegen
              sie in einem realistischen Bereich?
            </p>
          </div>
          <p>
            Falls nicht, sind die Priors zu vage (erzeugen extreme Werte)
            oder zu eng (schließen realistische Werte aus). Das ist dein
            erster Modellcheck — ganz ohne echte Daten.
          </p>
        </CardContent>
      </Card>

      {/* ═══════════════════════════════════════════════════════════════════ */}
      {/* 3. Interactive: Prior Predictive */}
      {/* ═══════════════════════════════════════════════════════════════════ */}
      <Card>
        <CardHeader>
          <CardTitle>3. Interactive: Prior Predictive Simulation</CardTitle>
          <CardDescription>
            Wähle Priors und beobachte, welche Datensätze sie erzeugen
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <p>
            Unser einfaches Modell:{" "}
            <InlineMath math="y_i \sim \mathcal{N}(\mu, \sigma^2)" />, mit
            Priors:
          </p>
          <BlockMath math="\mu \sim \mathcal{N}(\mu_0, \tau^2), \quad \sigma \sim \text{HalfNormal}(s)" />

          {/* Controls */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="space-y-2">
              <label className="text-sm font-medium">
                Prior-Mittelwert <InlineMath math="\mu_0" />:{" "}
                <Badge variant="secondary">{priorMuMean}</Badge>
              </label>
              <Slider
                min={-20}
                max={20}
                step={1}
                value={[priorMuMean]}
                onValueChange={(v: any) => setPriorMuMean(v[0])}
              />
            </div>
            <div className="space-y-2">
              <label className="text-sm font-medium">
                Prior-Breite <InlineMath math="\tau" />:{" "}
                <Badge variant="secondary">{priorMuSd}</Badge>
              </label>
              <Slider
                min={0.5}
                max={30}
                step={0.5}
                value={[priorMuSd]}
                onValueChange={(v: any) => setPriorMuSd(v[0])}
              />
            </div>
            <div className="space-y-2">
              <label className="text-sm font-medium">
                Sigma-Skala <InlineMath math="s" />:{" "}
                <Badge variant="secondary">{priorSigmaScale}</Badge>
              </label>
              <Slider
                min={0.5}
                max={20}
                step={0.5}
                value={[priorSigmaScale]}
                onValueChange={(v: any) => setPriorSigmaScale(v[0])}
              />
            </div>
          </div>

          <Button onClick={handleNewPriorSample}>
            Neue Stichproben aus dem Prior ziehen
          </Button>

          {/* Prior predictive density lines */}
          <Tabs defaultValue="lines">
            <TabsList>
              <TabsTrigger value="lines">Einzelne Datensätze</TabsTrigger>
              <TabsTrigger value="histogram">Gesamtverteilung</TabsTrigger>
            </TabsList>

            <TabsContent value="lines" className="space-y-2">
              <p className="text-sm text-muted-foreground">
                Jede Linie zeigt die Dichte eines Datensatzes, der aus einem
                Prior-Draw erzeugt wurde. Beachte die Variation!
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                      dataKey="x"
                      type="number"
                      domain={["auto", "auto"]}
                      tickFormatter={(v: any) => v.toFixed(0)}
                    />
                    <YAxis tickFormatter={(v: any) => v.toFixed(2)} />
                    <Tooltip
                      formatter={(value: any) => [
                        Number(value).toFixed(3),
                        "Dichte",
                      ]}
                      labelFormatter={(label: any) => `x = ${Number(label).toFixed(1)}`}
                    />
                    {priorPredictiveData.map((dataset, idx) => (
                      <Line
                        key={idx}
                        data={dataset}
                        dataKey="density"
                        stroke={ppColors[idx % ppColors.length]}
                        strokeWidth={1.5}
                        strokeOpacity={0.6}
                        dot={false}
                        isAnimationActive={false}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </TabsContent>

            <TabsContent value="histogram" className="space-y-2">
              <p className="text-sm text-muted-foreground">
                Alle Prior-Predictive-Samples zusammen als Histogramm.
                Breite Priors → breite Verteilung.
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={priorPredHistogram}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                      dataKey="x"
                      tickFormatter={(v: any) => Number(v).toFixed(0)}
                    />
                    <YAxis />
                    <Tooltip
                      formatter={(value: any) => [value, "Anzahl"]}
                      labelFormatter={(label: any) => `x ≈ ${Number(label).toFixed(1)}`}
                    />
                    <Bar
                      dataKey="count"
                      fill="#8884d8"
                      fillOpacity={0.7}
                      isAnimationActive={false}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </TabsContent>
          </Tabs>

          <div className="bg-muted/50 rounded-lg p-4">
            <p className="text-sm">
              <strong>Probiere es aus:</strong> Setze{" "}
              <InlineMath math="\tau = 30" /> und beobachte, wie die
              Prior-Predictive-Verteilung extrem breit wird. Dann setze{" "}
              <InlineMath math="\tau = 1" /> — die Datensätze clustern eng
              um <InlineMath math="\mu_0" />.
            </p>
          </div>
        </CardContent>
      </Card>

      {/* ═══════════════════════════════════════════════════════════════════ */}
      {/* 4. Posterior Predictive Checks */}
      {/* ═══════════════════════════════════════════════════════════════════ */}
      <Card>
        <CardHeader>
          <CardTitle>4. Posterior Predictive Checks</CardTitle>
          <CardDescription>
            Nach dem Fitten: Kann das Modell die beobachteten Daten
            reproduzieren?
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <p>
            Nach dem MCMC-Sampling hast du Posterior-Draws{" "}
            <InlineMath math="\theta^{(s)} \sim p(\theta \mid y)" />. Jetzt
            simulierst du <strong>neue Daten</strong> aus jedem Draw:
          </p>
          <BlockMath math="y^{rep, (s)} \sim p(y \mid \theta^{(s)})" />
          <p>
            Die <strong>Posterior Predictive Distribution</strong> ist:
          </p>
          <BlockMath math="p(y^{rep} \mid y) = \int p(y^{rep} \mid \theta)\, p(\theta \mid y)\, d\theta" />
          <p>
            Der entscheidende Vergleich: <strong>Wie gut stimmen die
            simulierten Daten <InlineMath math="y^{rep}" /> mit den
            beobachteten Daten <InlineMath math="y" /> überein?</strong>
          </p>
          <ul className="list-disc list-inside space-y-2 ml-4">
            <li>
              <strong>Gute Übereinstimmung:</strong> Das Modell erfasst die
              wesentlichen Muster der Daten.
            </li>
            <li>
              <strong>Systematische Abweichungen:</strong> Das Modell hat
              Schwächen — z.B. fehlende Schiefe, falsche Varianz, oder
              unmodellierte Cluster.
            </li>
          </ul>
        </CardContent>
      </Card>

      {/* ═══════════════════════════════════════════════════════════════════ */}
      {/* 5. Interactive: Posterior Predictive */}
      {/* ═══════════════════════════════════════════════════════════════════ */}
      <Card>
        <CardHeader>
          <CardTitle>5. Interactive: Posterior Predictive Check</CardTitle>
          <CardDescription>
            Beobachtete Daten vs. Posterior-Predictive — erkennst du den
            Misfit?
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <p>
            Die beobachteten Daten (blau) stammen aus einer{" "}
            <strong>rechtsschiefen Mischverteilung</strong>. Unser Modell ist
            jedoch eine symmetrische Normalverteilung. Der Posterior
            Predictive Check zeigt diesen Misfit.
          </p>

          <Tabs value={postTab} onValueChange={setPostTab}>
            <TabsList>
              <TabsTrigger value="overlay">Dichte-Overlay</TabsTrigger>
              <TabsTrigger value="histogram">Histogramm-Vergleich</TabsTrigger>
            </TabsList>

            <TabsContent value="overlay" className="space-y-2">
              <p className="text-sm text-muted-foreground">
                Beobachtete Verteilung (blau, gefüllt) vs.
                Posterior-Predictive-Draws (graue Linien). Beachte: Das
                Modell kann die Rechtsschiefe nicht abbilden.
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart
                    data={posteriorPredictiveData}
                    margin={{ top: 5, right: 20, bottom: 5, left: 0 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                      dataKey="x"
                      tickFormatter={(v: any) => Number(v).toFixed(0)}
                    />
                    <YAxis tickFormatter={(v: any) => Number(v).toFixed(2)} />
                    <Tooltip
                      formatter={(value: any) => [
                        Number(value).toFixed(3),
                        "Dichte",
                      ]}
                      labelFormatter={(label: any) => `x = ${Number(label).toFixed(1)}`}
                    />
                    {/* Posterior predictive lines */}
                    {Array.from({ length: 12 }).map((_, d) => (
                      <Area
                        key={`pp-${d}`}
                        dataKey={`pp${d}`}
                        stroke="#9ca3af"
                        strokeWidth={1}
                        strokeOpacity={0.4}
                        fill="none"
                        isAnimationActive={false}
                      />
                    ))}
                    {/* "Observed" density as filled area */}
                    <Area
                      dataKey="pp0"
                      stroke="#3b82f6"
                      strokeWidth={2}
                      fill="#3b82f6"
                      fillOpacity={0.15}
                      isAnimationActive={false}
                      name="Modell-Fit"
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
              <div className="bg-amber-50 dark:bg-amber-950/30 rounded-lg p-4 border border-amber-200 dark:border-amber-800">
                <p className="text-sm">
                  <strong>Misfit erkannt!</strong> Die Posterior-Predictive-
                  Verteilungen sind alle symmetrisch, aber die echten Daten
                  haben einen rechtsschiefen Schwanz. Ein besseres Modell
                  könnte z.B. eine Skew-Normal- oder Mischverteilung sein.
                </p>
              </div>
            </TabsContent>

            <TabsContent value="histogram" className="space-y-2">
              <p className="text-sm text-muted-foreground">
                Blaue Balken: beobachtete Häufigkeiten. Orangene Balken:
                durchschnittliche Posterior-Predictive-Häufigkeiten.
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={ppcHistogramData}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                      dataKey="x"
                      tickFormatter={(v: any) => Number(v).toFixed(1)}
                    />
                    <YAxis />
                    <Tooltip
                      formatter={(value: any, name: any) => [
                        value,
                        name === "observed" ? "Beobachtet" : "Vorhergesagt",
                      ]}
                      labelFormatter={(label: any) => `x ≈ ${Number(label).toFixed(1)}`}
                    />
                    <Legend
                      formatter={(value: any) =>
                        value === "observed" ? "Beobachtet" : "Posterior Pred."
                      }
                    />
                    <Bar
                      dataKey="observed"
                      fill="#3b82f6"
                      fillOpacity={0.7}
                      isAnimationActive={false}
                    />
                    <Bar
                      dataKey="predicted"
                      fill="#f59e0b"
                      fillOpacity={0.7}
                      isAnimationActive={false}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <p className="text-sm text-muted-foreground">
                Beachte die Abweichungen am rechten Rand: Das Normalmodell
                unterschätzt die Häufigkeit hoher Werte.
              </p>
            </TabsContent>
          </Tabs>
        </CardContent>
      </Card>

      {/* ═══════════════════════════════════════════════════════════════════ */}
      {/* 6. Calibration & LOO-PIT */}
      {/* ═══════════════════════════════════════════════════════════════════ */}
      <Card>
        <CardHeader>
          <CardTitle>6. Calibration &amp; LOO-PIT</CardTitle>
          <CardDescription>
            Leave-One-Out Probability Integral Transform für
            Modelldiagnostik
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <p>
            Ein noch strengerer Test ist der{" "}
            <strong>LOO-PIT</strong> (Leave-One-Out Probability Integral
            Transform). Die Idee:
          </p>
          <ol className="list-decimal list-inside space-y-2 ml-4">
            <li>
              Für jeden Datenpunkt <InlineMath math="y_i" /> berechne die
              LOO-Posterior-Predictive CDF an der Stelle{" "}
              <InlineMath math="y_i" />:
            </li>
          </ol>
          <BlockMath math="p_i = P(y^{rep}_i \leq y_i \mid y_{-i})" />
          <p>
            Falls das Modell korrekt kalibriert ist, sollten die{" "}
            <InlineMath math="p_i" />-Werte{" "}
            <strong>gleichverteilt auf [0, 1]</strong> sein. Abweichungen
            zeigen systematische Probleme:
          </p>
          <ul className="list-disc list-inside space-y-1 ml-4">
            <li>
              <strong>U-Form:</strong> Modell ist zu eng (Overdispersion
              nicht erfasst)
            </li>
            <li>
              <strong>Hügel-Form:</strong> Modell ist zu breit
            </li>
            <li>
              <strong>Schiefe:</strong> Systematische Verzerrung
            </li>
          </ul>

          <Separator />

          <div className="flex gap-4 items-center">
            <span className="text-sm font-medium">Modell:</span>
            <Button
              variant={looPitCalibrated ? "default" : "outline"}
              onClick={() => setLooPitCalibrated(true)}
            >
              Gut kalibriert
            </Button>
            <Button
              variant={!looPitCalibrated ? "default" : "outline"}
              onClick={() => setLooPitCalibrated(false)}
            >
              Schlecht kalibriert (zu eng)
            </Button>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={looPitData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis
                  dataKey="x"
                  tickFormatter={(v: any) => Number(v).toFixed(1)}
                  label={{
                    value: "PIT-Wert",
                    position: "insideBottom",
                    offset: -5,
                  }}
                />
                <YAxis
                  label={{
                    value: "Häufigkeit",
                    angle: -90,
                    position: "insideLeft",
                  }}
                />
                <Tooltip
                  formatter={(value: any) => [value, "Anzahl"]}
                  labelFormatter={(label: any) =>
                    `PIT ≈ ${Number(label).toFixed(2)}`
                  }
                />
                <Bar
                  dataKey="count"
                  fill={looPitCalibrated ? "#22c55e" : "#ef4444"}
                  fillOpacity={0.7}
                  isAnimationActive={false}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="bg-muted/50 rounded-lg p-4">
            <p className="text-sm">
              {looPitCalibrated ? (
                <>
                  <strong>Gleichverteilung:</strong> Die PIT-Werte sind
                  ungefähr gleichverteilt — das Modell ist gut kalibriert.
                  Jeder Datenpunkt wird im Erwartungswert von der
                  Posterior-Predictive gut abgedeckt.
                </>
              ) : (
                <>
                  <strong>U-Form:</strong> Zu viele Werte nahe 0 und 1
                  bedeuten, dass das Modell zu enge Vorhersageintervalle
                  macht. Die Daten liegen häufiger in den Tails als erwartet.
                </>
              )}
            </p>
          </div>
        </CardContent>
      </Card>

      {/* ═══════════════════════════════════════════════════════════════════ */}
      {/* 7. PyMC Code */}
      {/* ═══════════════════════════════════════════════════════════════════ */}
      <Card>
        <CardHeader>
          <CardTitle>7. PyMC Code</CardTitle>
          <CardDescription>
            Prior &amp; Posterior Predictive Checks in der Praxis
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <Tabs defaultValue="prior">
            <TabsList>
              <TabsTrigger value="prior">Prior Predictive</TabsTrigger>
              <TabsTrigger value="posterior">Posterior Predictive</TabsTrigger>
              <TabsTrigger value="diagnostics">Diagnostik</TabsTrigger>
            </TabsList>

            <TabsContent value="prior" className="space-y-3">
              <p className="text-sm text-muted-foreground">
                Mit <code>pm.sample_prior_predictive()</code> generierst du
                Daten rein aus dem Prior — kein MCMC nötig.
              </p>
              <pre className="bg-muted rounded-lg p-4 text-sm overflow-x-auto">
                <code>{`import pymc as pm
import arviz as az

with pm.Model() as model:
    # Priors
    mu = pm.Normal("mu", mu=0, sigma=10)
    sigma = pm.HalfNormal("sigma", sigma=5)

    # Likelihood
    y_obs = pm.Normal("y_obs", mu=mu, sigma=sigma,
                      observed=data)

    # Prior Predictive Check
    prior_pred = pm.sample_prior_predictive(
        samples=500, random_seed=42
    )

# Visualisierung
az.plot_ppc(prior_pred, group="prior",
            kind="cumulative")
`}</code>
              </pre>
              <div className="bg-muted/50 rounded-lg p-3">
                <p className="text-sm">
                  <strong>Tipp:</strong> Verwende{" "}
                  <code>kind=&quot;cumulative&quot;</code> für einen
                  übersichtlicheren Vergleich als Density-Plots.
                </p>
              </div>
            </TabsContent>

            <TabsContent value="posterior" className="space-y-3">
              <p className="text-sm text-muted-foreground">
                Nach dem Sampling ziehst du Posterior-Predictive-Samples und
                vergleichst sie mit den beobachteten Daten.
              </p>
              <pre className="bg-muted rounded-lg p-4 text-sm overflow-x-auto">
                <code>{`with model:
    # MCMC Sampling
    trace = pm.sample(2000, tune=1000,
                      random_seed=42)

    # Posterior Predictive Check
    post_pred = pm.sample_posterior_predictive(
        trace, random_seed=42
    )

# Vergleich: beobachtet vs. simuliert
az.plot_ppc(post_pred, kind="overlay",
            num_pp_samples=100)

# Statistik-basierter Check
az.plot_ppc(post_pred, kind="scatter")
`}</code>
              </pre>
            </TabsContent>

            <TabsContent value="diagnostics" className="space-y-3">
              <p className="text-sm text-muted-foreground">
                LOO-PIT und weitere Diagnostik-Tools in ArviZ.
              </p>
              <pre className="bg-muted rounded-lg p-4 text-sm overflow-x-auto">
                <code>{`# LOO-PIT Histogramm
az.plot_loo_pit(idata=post_pred, y="y_obs")

# LOO Cross-Validation
loo_result = az.loo(trace, pointwise=True)
print(loo_result)

# Vergleich mehrerer Modelle
az.compare({
    "Normal": trace_normal,
    "SkewNormal": trace_skew,
    "StudentT": trace_t,
})

# Posterior Predictive p-values
# Teste spezifische Statistiken
az.plot_bpv(post_pred, kind="p_value")
`}</code>
              </pre>
              <div className="bg-muted/50 rounded-lg p-3">
                <p className="text-sm">
                  <strong>Workflow:</strong> Prior Predictive Check →
                  Fitten → Posterior Predictive Check → LOO-PIT →
                  ggf. Modell anpassen und wiederholen.
                </p>
              </div>
            </TabsContent>
          </Tabs>
        </CardContent>
      </Card>

      {/* ═══════════════════════════════════════════════════════════════════ */}
      {/* 8. Key Takeaways */}
      {/* ═══════════════════════════════════════════════════════════════════ */}
      <Card>
        <CardHeader>
          <CardTitle>8. Key Takeaways</CardTitle>
          <CardDescription>
            Die wichtigsten Punkte dieser Lektion
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="bg-muted/50 rounded-lg p-4 space-y-2">
              <h4 className="font-semibold flex items-center gap-2">
                <Badge variant="secondary">1</Badge>
                Generativ denken
              </h4>
              <p className="text-sm">
                Beschreibe immer zuerst den datengenerierenden Prozess:
                Parameter → Daten. Das erzwingt Klarheit über Annahmen.
              </p>
            </div>
            <div className="bg-muted/50 rounded-lg p-4 space-y-2">
              <h4 className="font-semibold flex items-center gap-2">
                <Badge variant="secondary">2</Badge>
                Prior Predictive Checks
              </h4>
              <p className="text-sm">
                Simuliere Daten aus dem Prior, bevor du fittest. Unrealistische
                Prior-Predictive-Daten = schlechte Priors.
              </p>
            </div>
            <div className="bg-muted/50 rounded-lg p-4 space-y-2">
              <h4 className="font-semibold flex items-center gap-2">
                <Badge variant="secondary">3</Badge>
                Posterior Predictive Checks
              </h4>
              <p className="text-sm">
                Nach dem Fitten: Vergleiche simulierte Daten aus dem Posterior
                mit den beobachteten. Systematische Abweichungen zeigen
                Modellschwächen.
              </p>
            </div>
            <div className="bg-muted/50 rounded-lg p-4 space-y-2">
              <h4 className="font-semibold flex items-center gap-2">
                <Badge variant="secondary">4</Badge>
                LOO-PIT für Kalibrierung
              </h4>
              <p className="text-sm">
                LOO-PIT-Histogramme sollten gleichverteilt sein. U-Form =
                Modell zu eng, Hügel = Modell zu breit.
              </p>
            </div>
            <div className="bg-muted/50 rounded-lg p-4 space-y-2">
              <h4 className="font-semibold flex items-center gap-2">
                <Badge variant="secondary">5</Badge>
                Iterativer Workflow
              </h4>
              <p className="text-sm">
                Modellierung ist iterativ: Prior Check → Fit → Posterior
                Check → Modell verbessern → wiederholen.
              </p>
            </div>
            <div className="bg-muted/50 rounded-lg p-4 space-y-2">
              <h4 className="font-semibold flex items-center gap-2">
                <Badge variant="secondary">6</Badge>
                PyMC macht es einfach
              </h4>
              <p className="text-sm">
                <code>sample_prior_predictive()</code>,{" "}
                <code>sample_posterior_predictive()</code> und{" "}
                <code>az.plot_ppc()</code> — drei Zeilen für robuste
                Modelldiagnostik.
              </p>
            </div>
          </div>

          <Separator />

          <div className="bg-blue-50 dark:bg-blue-950/30 rounded-lg p-4 border border-blue-200 dark:border-blue-800">
            <BlockMath math="\underbrace{p(y^{rep} \mid y)}_{\text{Posterior Predictive}} = \int \underbrace{p(y^{rep} \mid \theta)}_{\text{Likelihood}} \cdot \underbrace{p(\theta \mid y)}_{\text{Posterior}}\, d\theta" />
            <p className="text-sm text-center mt-2">
              Die zentrale Formel: Die Posterior-Predictive-Verteilung
              integriert über die gesamte Posterior-Unsicherheit in den
              Parametern.
            </p>
          </div>
        </CardContent>
      </Card>

      {/* ═══════════════════════════════════════════════════════════════════ */}
      {/* Navigation */}
      {/* ═══════════════════════════════════════════════════════════════════ */}
      <div className="flex justify-between text-sm pt-4">
        <a
          href="/lessons/7-model-comparison"
          className="text-muted-foreground hover:text-foreground transition-colors"
        >
          &larr; Lesson 7: Model Comparison
        </a>
        <a
          href="/lessons/9-glms"
          className="text-muted-foreground hover:text-foreground transition-colors"
        >
          Lesson 9: GLMs &rarr;
        </a>
      </div>
    </div>
  );
}
