"use client";

import { useState, useMemo } from "react";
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
  ScatterChart,
  Scatter,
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

function boxMullerNormal(rng: () => number): number {
  const u1 = rng();
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1 + 1e-10)) * Math.cos(2 * Math.PI * u2);
}

// ─── Data Generators ────────────────────────────────────────────────────────

function generateLogisticData(n: number, seed: number = 42) {
  const rng = mulberry32(seed);
  const data: { x: number; y: number }[] = [];
  for (let i = 0; i < n; i++) {
    const x = -4 + (8 * i) / (n - 1) + boxMullerNormal(rng) * 0.3;
    const p = 1 / (1 + Math.exp(-(0.5 + 1.2 * x)));
    const y = rng() < p ? 1 : 0;
    data.push({ x: Math.round(x * 100) / 100, y });
  }
  return data;
}

function generatePoissonData(n: number, seed: number = 77) {
  const rng = mulberry32(seed);
  const data: { x: number; y: number }[] = [];
  for (let i = 0; i < n; i++) {
    const x = (3 * i) / (n - 1) + boxMullerNormal(rng) * 0.15;
    const lambda = Math.exp(0.3 + 0.6 * x);
    // Poisson sampling via inverse CDF
    let k = 0;
    let p = Math.exp(-lambda);
    let s = p;
    const u = rng();
    while (u > s && k < 50) {
      k++;
      p *= lambda / k;
      s += p;
    }
    data.push({ x: Math.round(x * 100) / 100, y: k });
  }
  return data;
}

const LOGISTIC_DATA = generateLogisticData(60, 42);
const POISSON_DATA = generatePoissonData(50, 77);

// ─── Link Functions ─────────────────────────────────────────────────────────

function logit(p: number): number {
  const clamped = Math.max(0.001, Math.min(0.999, p));
  return Math.log(clamped / (1 - clamped));
}

function invLogit(eta: number): number {
  return 1 / (1 + Math.exp(-eta));
}

function expLink(eta: number): number {
  return Math.exp(eta);
}

// ─── Component ──────────────────────────────────────────────────────────────

export default function GLMsLesson() {
  // Link function explorer
  const [linkIntercept, setLinkIntercept] = useState(0);
  const [linkSlope, setLinkSlope] = useState(1);
  const [activeLink, setActiveLink] = useState<"logit" | "log" | "identity">("logit");

  // Logistic regression
  const [logBeta0, setLogBeta0] = useState(0.5);
  const [logBeta1, setLogBeta1] = useState(1.2);

  // Poisson regression
  const [poisBeta0, setPoisBeta0] = useState(0.3);
  const [poisBeta1, setPoisBeta1] = useState(0.6);

  // Choose your GLM
  const [glmChoice, setGlmChoice] = useState<"binary" | "count" | "continuous">("binary");

  // ── Link function visualization data ──────────────────────────────────────

  const linkData = useMemo(() => {
    const points: { x: number; eta: number; mu: number }[] = [];
    const xMin = -5;
    const xMax = 5;
    const steps = 100;
    for (let i = 0; i <= steps; i++) {
      const x = xMin + (xMax - xMin) * (i / steps);
      const eta = linkIntercept + linkSlope * x;
      let mu: number;
      if (activeLink === "logit") {
        mu = invLogit(eta);
      } else if (activeLink === "log") {
        mu = Math.min(expLink(eta), 50);
      } else {
        mu = eta;
      }
      points.push({
        x: Math.round(x * 100) / 100,
        eta: Math.round(eta * 100) / 100,
        mu: Math.round(mu * 1000) / 1000,
      });
    }
    return points;
  }, [linkIntercept, linkSlope, activeLink]);

  // ── Logistic regression curve ─────────────────────────────────────────────

  const logisticCurve = useMemo(() => {
    const points: { x: number; p: number }[] = [];
    for (let i = 0; i <= 100; i++) {
      const x = -5 + (10 * i) / 100;
      const eta = logBeta0 + logBeta1 * x;
      const p = invLogit(eta);
      points.push({
        x: Math.round(x * 100) / 100,
        p: Math.round(p * 1000) / 1000,
      });
    }
    return points;
  }, [logBeta0, logBeta1]);

  const decisionBoundary = useMemo(() => {
    if (Math.abs(logBeta1) < 0.01) return null;
    return -logBeta0 / logBeta1;
  }, [logBeta0, logBeta1]);

  // ── Poisson regression curve ──────────────────────────────────────────────

  const poissonCurve = useMemo(() => {
    const points: { x: number; lambda: number }[] = [];
    for (let i = 0; i <= 100; i++) {
      const x = (3 * i) / 100;
      const eta = poisBeta0 + poisBeta1 * x;
      const lambda = expLink(eta);
      points.push({
        x: Math.round(x * 100) / 100,
        lambda: Math.round(lambda * 100) / 100,
      });
    }
    return points;
  }, [poisBeta0, poisBeta1]);

  // ── Poisson PMF for current rate ──────────────────────────────────────────

  const poissonPMF = useMemo(() => {
    const midLambda = expLink(poisBeta0 + poisBeta1 * 1.5);
    const pmf: { k: number; prob: number }[] = [];
    for (let k = 0; k <= 15; k++) {
      let lp = -midLambda + k * Math.log(midLambda);
      let fac = 0;
      for (let j = 2; j <= k; j++) fac += Math.log(j);
      lp -= fac;
      pmf.push({ k, prob: Math.round(Math.exp(lp) * 1000) / 1000 });
    }
    return pmf;
  }, [poisBeta0, poisBeta1]);

  // ── GLM chooser data ─────────────────────────────────────────────────────

  const glmInfo = useMemo(() => {
    switch (glmChoice) {
      case "binary":
        return {
          family: "Bernoulli",
          link: "Logit",
          formula: "\\text{logit}(p) = \\beta_0 + \\beta_1 x",
          pymc: "pm.Bernoulli",
          description:
            "Binäre Ergebnisse (ja/nein, 0/1). Die Logit-Link-Funktion bildet Wahrscheinlichkeiten auf die reelle Zahlenachse ab.",
          example: "Spam-Erkennung, Krankheitsdiagnose, Kundenabwanderung",
        };
      case "count":
        return {
          family: "Poisson",
          link: "Log",
          formula: "\\log(\\lambda) = \\beta_0 + \\beta_1 x",
          pymc: "pm.Poisson",
          description:
            "Zähldaten (0, 1, 2, ...). Die Log-Link-Funktion stellt sicher, dass der Erwartungswert immer positiv ist.",
          example: "Anzahl Tore, Unfälle pro Tag, Website-Besuche",
        };
      case "continuous":
        return {
          family: "Normal (Gaussian)",
          link: "Identity",
          formula: "\\mu = \\beta_0 + \\beta_1 x",
          pymc: "pm.Normal",
          description:
            "Stetige Ergebnisse ohne Beschränkungen. Die Identity-Link-Funktion ändert nichts am linearen Prädiktor — das ist die klassische lineare Regression.",
          example: "Temperatur, Gewicht, Preis",
        };
    }
  }, [glmChoice]);

  return (
    <div className="max-w-4xl mx-auto px-4 py-12 font-sans space-y-10">
      {/* Header */}
      <div className="space-y-3">
        <div className="flex items-center gap-3">
          <Badge variant="secondary" className="text-sm">
            Lesson 9
          </Badge>
          <Badge variant="outline" className="text-sm">
            ~25 min
          </Badge>
        </div>
        <h1 className="text-4xl font-bold tracking-tight">
          Generalized Linear Models (GLMs)
        </h1>
        <p className="text-lg text-muted-foreground">
          Erweitere dein Modellierungsrepertoire über die lineare Regression hinaus —
          für binäre Ergebnisse, Zähldaten und mehr.
        </p>
      </div>

      <Separator />

      {/* ═══ Section 1: Beyond Linear ═══ */}
      <Card>
        <CardHeader>
          <CardTitle className="text-2xl">1. Beyond Linear</CardTitle>
          <CardDescription>
            Warum lineare Regression nicht immer ausreicht
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <p>
            Lineare Regression ist ein mächtiges Werkzeug — aber sie hat klare Grenzen.
            Was passiert, wenn die Zielvariable <strong>nicht stetig und unbeschränkt</strong> ist?
          </p>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <Card className="border-orange-200 bg-orange-50/50 dark:bg-orange-950/20">
              <CardContent className="pt-4 space-y-2">
                <h3 className="font-semibold text-orange-700 dark:text-orange-400">
                  Binäre Ergebnisse
                </h3>
                <p className="text-sm text-muted-foreground">
                  Ja oder Nein? Spam oder Ham? Krank oder gesund? Die Vorhersage muss
                  zwischen 0 und 1 liegen — eine Gerade kann das nicht garantieren.
                </p>
                <InlineMath math="y \in \{0, 1\}" />
              </CardContent>
            </Card>

            <Card className="border-blue-200 bg-blue-50/50 dark:bg-blue-950/20">
              <CardContent className="pt-4 space-y-2">
                <h3 className="font-semibold text-blue-700 dark:text-blue-400">
                  Zähldaten
                </h3>
                <p className="text-sm text-muted-foreground">
                  Wie viele Tore fallen? Wie viele Unfälle pro Tag? Zähldaten sind
                  ganzzahlig und nicht-negativ — eine Gerade kann negative Werte vorhersagen.
                </p>
                <InlineMath math="y \in \{0, 1, 2, \ldots\}" />
              </CardContent>
            </Card>

            <Card className="border-green-200 bg-green-50/50 dark:bg-green-950/20">
              <CardContent className="pt-4 space-y-2">
                <h3 className="font-semibold text-green-700 dark:text-green-400">
                  Beschränkte Werte
                </h3>
                <p className="text-sm text-muted-foreground">
                  Anteile, Wahrscheinlichkeiten, Raten — viele Variablen haben natürliche
                  Ober- und Untergrenzen, die ein lineares Modell ignoriert.
                </p>
                <InlineMath math="y \in [0, 1]" />
              </CardContent>
            </Card>
          </div>

          <p>
            Die Lösung: <strong>Generalized Linear Models (GLMs)</strong> erweitern die
            lineare Regression, indem sie eine <em>Link-Funktion</em> und eine passende
            <em> Verteilungsfamilie</em> einführen.
          </p>
        </CardContent>
      </Card>

      {/* ═══ Section 2: The GLM Framework ═══ */}
      <Card>
        <CardHeader>
          <CardTitle className="text-2xl">2. The GLM Framework</CardTitle>
          <CardDescription>
            Drei Bausteine: Verteilung, Link-Funktion, linearer Prädiktor
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <p>
            Jedes GLM besteht aus drei Komponenten, die zusammenwirken:
          </p>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <Card className="border-purple-200 bg-purple-50/30 dark:bg-purple-950/20">
              <CardContent className="pt-4 space-y-2 text-center">
                <Badge variant="secondary" className="bg-purple-100 text-purple-700">
                  1. Random Component
                </Badge>
                <p className="text-sm">
                  Die <strong>Verteilungsfamilie</strong> für die Zielvariable
                </p>
                <BlockMath math="y_i \sim \text{Family}(\mu_i)" />
                <p className="text-xs text-muted-foreground">
                  z.B. Normal, Bernoulli, Poisson
                </p>
              </CardContent>
            </Card>

            <Card className="border-teal-200 bg-teal-50/30 dark:bg-teal-950/20">
              <CardContent className="pt-4 space-y-2 text-center">
                <Badge variant="secondary" className="bg-teal-100 text-teal-700">
                  2. Systematic Component
                </Badge>
                <p className="text-sm">
                  Der <strong>lineare Prädiktor</strong>
                </p>
                <BlockMath math="\eta_i = \beta_0 + \beta_1 x_{i1} + \ldots" />
                <p className="text-xs text-muted-foreground">
                  Wie bei linearer Regression
                </p>
              </CardContent>
            </Card>

            <Card className="border-amber-200 bg-amber-50/30 dark:bg-amber-950/20">
              <CardContent className="pt-4 space-y-2 text-center">
                <Badge variant="secondary" className="bg-amber-100 text-amber-700">
                  3. Link Function
                </Badge>
                <p className="text-sm">
                  Verbindet <InlineMath math="\mu" /> mit <InlineMath math="\eta" />
                </p>
                <BlockMath math="g(\mu_i) = \eta_i" />
                <p className="text-xs text-muted-foreground">
                  z.B. logit, log, identity
                </p>
              </CardContent>
            </Card>
          </div>

          <div className="bg-muted/50 rounded-lg p-4 space-y-2">
            <p className="font-medium">Zusammengefasst:</p>
            <BlockMath math="g\bigl(E[y_i]\bigr) = \eta_i = \mathbf{x}_i^\top \boldsymbol{\beta}" />
            <p className="text-sm text-muted-foreground">
              Die Link-Funktion <InlineMath math="g" /> transformiert den Erwartungswert
              so, dass er mit dem linearen Prädiktor zusammenpasst. Die inverse
              Link-Funktion <InlineMath math="g^{-1}" /> bildet zurück auf die
              natürliche Skala.
            </p>
          </div>
        </CardContent>
      </Card>

      {/* ═══ Section 3: Interactive Link Functions ═══ */}
      <Card>
        <CardHeader>
          <CardTitle className="text-2xl">3. Interactive: Link Functions</CardTitle>
          <CardDescription>
            Wie verschiedene Link-Funktionen den linearen Prädiktor transformieren
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <Tabs value={activeLink} onValueChange={(v: any) => setActiveLink(v)}>
            <TabsList>
              <TabsTrigger value="logit">Logit</TabsTrigger>
              <TabsTrigger value="log">Log</TabsTrigger>
              <TabsTrigger value="identity">Identity</TabsTrigger>
            </TabsList>

            <TabsContent value="logit" className="space-y-2">
              <p className="text-sm text-muted-foreground">
                Die <strong>Logit-Link</strong> bildet Wahrscheinlichkeiten{" "}
                <InlineMath math="p \in (0, 1)" /> auf{" "}
                <InlineMath math="\eta \in (-\infty, +\infty)" /> ab.
              </p>
              <BlockMath math="g(p) = \log\frac{p}{1-p} = \eta \quad \Leftrightarrow \quad p = \frac{1}{1 + e^{-\eta}}" />
            </TabsContent>

            <TabsContent value="log" className="space-y-2">
              <p className="text-sm text-muted-foreground">
                Die <strong>Log-Link</strong> stellt sicher, dass{" "}
                <InlineMath math="\mu > 0" /> — perfekt für Zähldaten und Raten.
              </p>
              <BlockMath math="g(\mu) = \log(\mu) = \eta \quad \Leftrightarrow \quad \mu = e^{\eta}" />
            </TabsContent>

            <TabsContent value="identity" className="space-y-2">
              <p className="text-sm text-muted-foreground">
                Die <strong>Identity-Link</strong> ändert nichts:{" "}
                <InlineMath math="\mu = \eta" />. Das ist klassische lineare Regression.
              </p>
              <BlockMath math="g(\mu) = \mu = \eta" />
            </TabsContent>
          </Tabs>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-3">
              <label className="text-sm font-medium">
                Intercept (<InlineMath math={`\\beta_0 = ${linkIntercept.toFixed(1)}`} />)
              </label>
              <Slider
                min={-3}
                max={3}
                step={0.1}
                value={[linkIntercept]}
                onValueChange={(v: any) => setLinkIntercept(v[0])}
              />
            </div>
            <div className="space-y-3">
              <label className="text-sm font-medium">
                Slope (<InlineMath math={`\\beta_1 = ${linkSlope.toFixed(1)}`} />)
              </label>
              <Slider
                min={-3}
                max={3}
                step={0.1}
                value={[linkSlope]}
                onValueChange={(v: any) => setLinkSlope(v[0])}
              />
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <p className="text-sm font-medium mb-2 text-center">
                Linearer Prädiktor <InlineMath math="\eta = \beta_0 + \beta_1 x" />
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={linkData}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                      dataKey="x"
                      type="number"
                      domain={[-5, 5]}
                      tickFormatter={(v: any) => v.toFixed(0)}
                    />
                    <YAxis tickFormatter={(v: any) => v.toFixed(1)} />
                    <Tooltip
                      formatter={(v: any) => v.toFixed(3)}
                      labelFormatter={(l: any) => `x = ${l}`}
                    />
                    <Line
                      dataKey="eta"
                      stroke="#6366f1"
                      dot={false}
                      strokeWidth={2}
                      name="η (linear predictor)"
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div>
              <p className="text-sm font-medium mb-2 text-center">
                Antwort <InlineMath math="\mu = g^{-1}(\eta)" />
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={linkData}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                      dataKey="x"
                      type="number"
                      domain={[-5, 5]}
                      tickFormatter={(v: any) => v.toFixed(0)}
                    />
                    <YAxis tickFormatter={(v: any) => v.toFixed(1)} />
                    <Tooltip
                      formatter={(v: any) => v.toFixed(3)}
                      labelFormatter={(l: any) => `x = ${l}`}
                    />
                    <Area
                      dataKey="mu"
                      stroke="#10b981"
                      fill="#10b981"
                      fillOpacity={0.15}
                      dot={false}
                      strokeWidth={2}
                      name="μ (response)"
                      isAnimationActive={false}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <p className="text-sm text-muted-foreground">
            Beobachte, wie die Link-Funktion den linearen Prädiktor{" "}
            <InlineMath math="\eta" /> auf die natürliche Skala von{" "}
            <InlineMath math="\mu" /> abbildet. Bei der Logit-Link wird{" "}
            <InlineMath math="\mu" /> immer zwischen 0 und 1 gehalten; bei der
            Log-Link bleibt <InlineMath math="\mu" /> immer positiv.
          </p>
        </CardContent>
      </Card>

      {/* ═══ Section 4: Logistic Regression ═══ */}
      <Card>
        <CardHeader>
          <CardTitle className="text-2xl">4. Logistic Regression</CardTitle>
          <CardDescription>
            Binäre Klassifikation mit dem Logit-Link
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <p>
            Logistische Regression ist das Standard-GLM für binäre Ergebnisse. Die
            Zielvariable ist <InlineMath math="y \in \{0, 1\}" />, und wir modellieren
            die Wahrscheinlichkeit <InlineMath math="P(y = 1 | x)" />:
          </p>

          <BlockMath math="P(y_i = 1) = \text{logit}^{-1}(\beta_0 + \beta_1 x_i) = \frac{1}{1 + e^{-(\beta_0 + \beta_1 x_i)}}" />

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-3">
              <label className="text-sm font-medium">
                Intercept (<InlineMath math={`\\beta_0 = ${logBeta0.toFixed(2)}`} />)
              </label>
              <Slider
                min={-3}
                max={3}
                step={0.05}
                value={[logBeta0]}
                onValueChange={(v: any) => setLogBeta0(v[0])}
              />
            </div>
            <div className="space-y-3">
              <label className="text-sm font-medium">
                Slope (<InlineMath math={`\\beta_1 = ${logBeta1.toFixed(2)}`} />)
              </label>
              <Slider
                min={-3}
                max={3}
                step={0.05}
                value={[logBeta1]}
                onValueChange={(v: any) => setLogBeta1(v[0])}
              />
            </div>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis
                  dataKey="x"
                  type="number"
                  domain={[-5, 5]}
                  name="x"
                  tickFormatter={(v: any) => v.toFixed(0)}
                />
                <YAxis
                  dataKey="y"
                  type="number"
                  domain={[-0.1, 1.1]}
                  name="y"
                  tickFormatter={(v: any) => v.toFixed(1)}
                />
                <Tooltip
                  formatter={(v: any) => v.toFixed(3)}
                  labelFormatter={(l: any) => `x = ${l}`}
                />
                <Scatter
                  data={LOGISTIC_DATA}
                  fill="#f59e0b"
                  opacity={0.6}
                  name="Datenpunkte"
                  isAnimationActive={false}
                />
              </ScatterChart>
            </ResponsiveContainer>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={logisticCurve}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis
                  dataKey="x"
                  type="number"
                  domain={[-5, 5]}
                  tickFormatter={(v: any) => v.toFixed(0)}
                />
                <YAxis
                  domain={[0, 1]}
                  tickFormatter={(v: any) => v.toFixed(1)}
                />
                <Tooltip
                  formatter={(v: any) => v.toFixed(3)}
                  labelFormatter={(l: any) => `x = ${l}`}
                />
                <Area
                  dataKey="p"
                  stroke="#ef4444"
                  fill="#ef4444"
                  fillOpacity={0.1}
                  strokeWidth={2}
                  dot={false}
                  name="P(y=1)"
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          {decisionBoundary !== null && (
            <div className="bg-muted/50 rounded-lg p-4 text-sm space-y-1">
              <p>
                <strong>Decision Boundary:</strong> Bei{" "}
                <InlineMath math={`x = ${decisionBoundary.toFixed(2)}`} /> ist{" "}
                <InlineMath math="P(y=1) = 0.5" />.
              </p>
              <p className="text-muted-foreground">
                Links davon wird Klasse 0 vorhergesagt, rechts davon Klasse 1.
              </p>
            </div>
          )}

          <p className="text-sm text-muted-foreground">
            Verschiebe die Slider, um zu sehen, wie Intercept und Slope die
            S-förmige Kurve beeinflussen. Ein größerer{" "}
            <InlineMath math="|\beta_1|" /> macht die Kurve steiler — das Modell
            wird &quot;sicherer&quot; in seiner Klassifikation.
          </p>
        </CardContent>
      </Card>

      {/* ═══ Section 5: Poisson Regression ═══ */}
      <Card>
        <CardHeader>
          <CardTitle className="text-2xl">5. Poisson Regression</CardTitle>
          <CardDescription>
            Zähldaten modellieren mit dem Log-Link
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <p>
            Wenn die Zielvariable <strong>ganzzahlige Zähldaten</strong> sind (z.B.
            Anzahl der Tore pro Spiel), verwenden wir eine Poisson-Verteilung mit
            Log-Link:
          </p>

          <BlockMath math="y_i \sim \text{Poisson}(\lambda_i), \quad \log(\lambda_i) = \beta_0 + \beta_1 x_i" />

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-3">
              <label className="text-sm font-medium">
                Intercept (<InlineMath math={`\\beta_0 = ${poisBeta0.toFixed(2)}`} />)
              </label>
              <Slider
                min={-1}
                max={2}
                step={0.05}
                value={[poisBeta0]}
                onValueChange={(v: any) => setPoisBeta0(v[0])}
              />
            </div>
            <div className="space-y-3">
              <label className="text-sm font-medium">
                Slope (<InlineMath math={`\\beta_1 = ${poisBeta1.toFixed(2)}`} />)
              </label>
              <Slider
                min={0}
                max={2}
                step={0.05}
                value={[poisBeta1]}
                onValueChange={(v: any) => setPoisBeta1(v[0])}
              />
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <p className="text-sm font-medium mb-2 text-center">
                Daten und geschätzte Rate <InlineMath math="\lambda(x)" />
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                      dataKey="x"
                      type="number"
                      domain={[0, 3]}
                      tickFormatter={(v: any) => v.toFixed(1)}
                    />
                    <YAxis tickFormatter={(v: any) => v.toFixed(0)} />
                    <Tooltip
                      formatter={(v: any) => Number(v).toFixed(2)}
                      labelFormatter={(l: any) => `x = ${l}`}
                    />
                    <Legend />
                    <Line
                      data={poissonCurve}
                      dataKey="lambda"
                      stroke="#6366f1"
                      dot={false}
                      strokeWidth={2}
                      name="λ(x) = exp(β₀ + β₁x)"
                      isAnimationActive={false}
                    />
                    <Line
                      data={POISSON_DATA}
                      dataKey="y"
                      stroke="none"
                      dot={{ fill: "#f59e0b", r: 3 }}
                      name="Beobachtungen"
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div>
              <p className="text-sm font-medium mb-2 text-center">
                Poisson-PMF bei <InlineMath math="x = 1.5" />
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={poissonPMF}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                      dataKey="k"
                      tickFormatter={(v: any) => v.toString()}
                    />
                    <YAxis tickFormatter={(v: any) => v.toFixed(2)} />
                    <Tooltip
                      formatter={(v: any) => Number(v).toFixed(3)}
                      labelFormatter={(l: any) => `k = ${l}`}
                    />
                    <Bar
                      dataKey="prob"
                      fill="#8b5cf6"
                      name="P(Y = k)"
                      isAnimationActive={false}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <p className="text-sm text-muted-foreground">
            Der Log-Link stellt sicher, dass <InlineMath math="\lambda" /> immer
            positiv ist — egal welche Werte <InlineMath math="\beta_0" /> und{" "}
            <InlineMath math="\beta_1" /> annehmen. Die rechte Grafik zeigt die
            Poisson-Verteilung an einem bestimmten Punkt.
          </p>
        </CardContent>
      </Card>

      {/* ═══ Section 6: Choose Your GLM ═══ */}
      <Card>
        <CardHeader>
          <CardTitle className="text-2xl">6. Interactive: Choose Your GLM</CardTitle>
          <CardDescription>
            Welches GLM passt zu deinem Problem?
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <p>
            Die Wahl des richtigen GLMs hängt von der Art der Zielvariable ab.
            Wähle den Datentyp und sieh, welches Modell empfohlen wird:
          </p>

          <div className="flex gap-3">
            <Button
              variant={glmChoice === "binary" ? "default" : "outline"}
              onClick={() => setGlmChoice("binary")}
            >
              Binär (0/1)
            </Button>
            <Button
              variant={glmChoice === "count" ? "default" : "outline"}
              onClick={() => setGlmChoice("count")}
            >
              Zähldaten
            </Button>
            <Button
              variant={glmChoice === "continuous" ? "default" : "outline"}
              onClick={() => setGlmChoice("continuous")}
            >
              Stetig
            </Button>
          </div>

          <div className="bg-muted/50 rounded-lg p-6 space-y-4">
            <div className="flex flex-wrap gap-2">
              <Badge variant="secondary">
                Familie: {glmInfo.family}
              </Badge>
              <Badge variant="secondary">
                Link: {glmInfo.link}
              </Badge>
              <Badge variant="outline">
                PyMC: {glmInfo.pymc}
              </Badge>
            </div>

            <BlockMath math={glmInfo.formula} />

            <p>{glmInfo.description}</p>

            <p className="text-sm text-muted-foreground">
              <strong>Beispiele:</strong> {glmInfo.example}
            </p>
          </div>

          <div className="overflow-hidden rounded-lg border">
            <table className="w-full text-sm">
              <thead className="bg-muted/50">
                <tr>
                  <th className="p-3 text-left font-medium">Datentyp</th>
                  <th className="p-3 text-left font-medium">Verteilung</th>
                  <th className="p-3 text-left font-medium">Link</th>
                  <th className="p-3 text-left font-medium">Bereich von <InlineMath math="\mu" /></th>
                </tr>
              </thead>
              <tbody>
                <tr className={glmChoice === "binary" ? "bg-primary/5" : ""}>
                  <td className="p-3 border-t">Binär</td>
                  <td className="p-3 border-t">Bernoulli</td>
                  <td className="p-3 border-t">Logit</td>
                  <td className="p-3 border-t"><InlineMath math="(0, 1)" /></td>
                </tr>
                <tr className={glmChoice === "count" ? "bg-primary/5" : ""}>
                  <td className="p-3 border-t">Zähldaten</td>
                  <td className="p-3 border-t">Poisson</td>
                  <td className="p-3 border-t">Log</td>
                  <td className="p-3 border-t"><InlineMath math="(0, \infty)" /></td>
                </tr>
                <tr className={glmChoice === "continuous" ? "bg-primary/5" : ""}>
                  <td className="p-3 border-t">Stetig</td>
                  <td className="p-3 border-t">Normal</td>
                  <td className="p-3 border-t">Identity</td>
                  <td className="p-3 border-t"><InlineMath math="(-\infty, \infty)" /></td>
                </tr>
              </tbody>
            </table>
          </div>
        </CardContent>
      </Card>

      {/* ═══ Section 7: PyMC Code ═══ */}
      <Card>
        <CardHeader>
          <CardTitle className="text-2xl">7. PyMC Code</CardTitle>
          <CardDescription>
            GLMs in PyMC implementieren
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <Tabs defaultValue="logistic">
            <TabsList>
              <TabsTrigger value="logistic">Logistic Regression</TabsTrigger>
              <TabsTrigger value="poisson">Poisson Regression</TabsTrigger>
            </TabsList>

            <TabsContent value="logistic" className="space-y-4">
              <p className="text-sm text-muted-foreground">
                Logistische Regression in PyMC — wir verwenden{" "}
                <code className="bg-muted px-1 rounded">pm.math.sigmoid</code> als
                inverse Logit-Funktion:
              </p>
              <pre className="bg-zinc-950 text-zinc-100 rounded-lg p-4 text-sm overflow-x-auto">
{`import pymc as pm
import numpy as np

# Daten
x = np.array([...])  # Feature
y = np.array([...])  # Binäres Outcome (0 oder 1)

with pm.Model() as logistic_model:
    # Priors
    beta0 = pm.Normal("beta0", mu=0, sigma=5)
    beta1 = pm.Normal("beta1", mu=0, sigma=5)

    # Linearer Prädiktor
    eta = beta0 + beta1 * x

    # Inverse Link (Logit → Wahrscheinlichkeit)
    p = pm.math.sigmoid(eta)

    # Likelihood
    y_obs = pm.Bernoulli("y_obs", p=p, observed=y)

    # Sampling
    trace = pm.sample(2000, tune=1000)

# Posterior zusammenfassen
pm.summary(trace, var_names=["beta0", "beta1"])`}
              </pre>
            </TabsContent>

            <TabsContent value="poisson" className="space-y-4">
              <p className="text-sm text-muted-foreground">
                Poisson-Regression in PyMC — die Log-Link wird über{" "}
                <code className="bg-muted px-1 rounded">pm.math.exp</code> invertiert:
              </p>
              <pre className="bg-zinc-950 text-zinc-100 rounded-lg p-4 text-sm overflow-x-auto">
{`import pymc as pm
import numpy as np

# Daten
x = np.array([...])  # Feature (z.B. Spielminuten)
y = np.array([...])  # Zähldaten (z.B. Tore)

with pm.Model() as poisson_model:
    # Priors
    beta0 = pm.Normal("beta0", mu=0, sigma=3)
    beta1 = pm.Normal("beta1", mu=0, sigma=3)

    # Linearer Prädiktor
    eta = beta0 + beta1 * x

    # Inverse Link (Log → Rate)
    lam = pm.math.exp(eta)

    # Likelihood
    y_obs = pm.Poisson("y_obs", mu=lam, observed=y)

    # Sampling
    trace = pm.sample(2000, tune=1000)

# Posterior zusammenfassen
pm.summary(trace, var_names=["beta0", "beta1"])`}
              </pre>
            </TabsContent>
          </Tabs>

          <div className="bg-muted/50 rounded-lg p-4 space-y-2">
            <p className="font-medium">Das Muster ist immer gleich:</p>
            <ol className="list-decimal list-inside space-y-1 text-sm text-muted-foreground">
              <li>
                Definiere Priors für die <InlineMath math="\beta" />-Koeffizienten
              </li>
              <li>
                Berechne den linearen Prädiktor{" "}
                <InlineMath math="\eta = \beta_0 + \beta_1 x" />
              </li>
              <li>
                Wende die <strong>inverse Link-Funktion</strong> an:{" "}
                <InlineMath math="\mu = g^{-1}(\eta)" />
              </li>
              <li>
                Verwende die passende <strong>Likelihood</strong>:{" "}
                <InlineMath math="y \sim \text{Family}(\mu)" />
              </li>
            </ol>
          </div>

          <p className="text-sm text-muted-foreground">
            <strong>Tipp:</strong> PyMC bietet auch{" "}
            <code className="bg-muted px-1 rounded">pm.GLM</code> als Shortcut — aber
            das explizite Aufbauen des Modells hilft beim Verständnis und gibt dir volle
            Kontrolle über Priors und Modellstruktur.
          </p>
        </CardContent>
      </Card>

      {/* ═══ Section 8: Key Takeaways ═══ */}
      <Card>
        <CardHeader>
          <CardTitle className="text-2xl">8. Key Takeaways</CardTitle>
          <CardDescription>
            Die wichtigsten Punkte dieser Lektion
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-3">
              <div className="flex items-start gap-2">
                <Badge variant="secondary" className="mt-0.5 shrink-0">1</Badge>
                <p className="text-sm">
                  <strong>GLMs erweitern die lineare Regression</strong> durch eine
                  Link-Funktion und eine passende Verteilungsfamilie. Das erlaubt uns,
                  nicht-stetige und beschränkte Zielvariablen zu modellieren.
                </p>
              </div>

              <div className="flex items-start gap-2">
                <Badge variant="secondary" className="mt-0.5 shrink-0">2</Badge>
                <p className="text-sm">
                  <strong>Die drei GLM-Komponenten:</strong> Random Component
                  (Verteilung), Systematic Component (linearer Prädiktor) und
                  Link-Funktion. Sie sind unabhängig voneinander wählbar.
                </p>
              </div>

              <div className="flex items-start gap-2">
                <Badge variant="secondary" className="mt-0.5 shrink-0">3</Badge>
                <p className="text-sm">
                  <strong>Logit-Link für binäre Daten:</strong> Bildet
                  Wahrscheinlichkeiten auf die reelle Achse ab. Die inverse
                  (Sigmoid) garantiert <InlineMath math="p \in (0,1)" />.
                </p>
              </div>
            </div>

            <div className="space-y-3">
              <div className="flex items-start gap-2">
                <Badge variant="secondary" className="mt-0.5 shrink-0">4</Badge>
                <p className="text-sm">
                  <strong>Log-Link für Zähldaten:</strong> Stellt sicher, dass die
                  Rate <InlineMath math="\lambda" /> immer positiv bleibt — perfekt
                  für Poisson-Modelle.
                </p>
              </div>

              <div className="flex items-start gap-2">
                <Badge variant="secondary" className="mt-0.5 shrink-0">5</Badge>
                <p className="text-sm">
                  <strong>In PyMC folgt jedes GLM dem gleichen Muster:</strong> Priors
                  definieren, linearen Prädiktor berechnen, inverse Link anwenden,
                  Likelihood setzen.
                </p>
              </div>

              <div className="flex items-start gap-2">
                <Badge variant="secondary" className="mt-0.5 shrink-0">6</Badge>
                <p className="text-sm">
                  <strong>Die Wahl des GLMs hängt vom Datentyp ab:</strong> Binär →
                  Bernoulli/Logit, Zähldaten → Poisson/Log, Stetig → Normal/Identity.
                </p>
              </div>
            </div>
          </div>

          <Separator />

          <div className="bg-muted/50 rounded-lg p-4 space-y-2">
            <p className="font-medium">Bayesian GLMs vs. frequentistische:</p>
            <p className="text-sm text-muted-foreground">
              Der Bayesianische Ansatz mit PyMC gibt uns nicht nur Punktschätzungen,
              sondern <strong>vollständige Posterior-Verteilungen</strong> für alle
              Parameter. Das bedeutet: Wir erhalten automatisch Unsicherheitsschätzungen
              und können Priors einbauen, die unser Vorwissen kodieren. Besonders bei
              kleinen Datensätzen oder komplexen Modellen ist das ein entscheidender
              Vorteil.
            </p>
          </div>
        </CardContent>
      </Card>

      {/* Navigation */}
      <div className="flex justify-between items-center pt-6">
        <a
          href="/lessons/8-model-checking"
          className="text-muted-foreground hover:text-foreground transition-colors"
        >
          &larr; Lesson 8: Model Checking
        </a>
        <a
          href="/lessons/10-mixture-models"
          className="text-muted-foreground hover:text-foreground transition-colors"
        >
          Lesson 10: Mixture Models &rarr;
        </a>
      </div>
    </div>
  );
}
