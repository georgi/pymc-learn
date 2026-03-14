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
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
  LineChart,
  Line,
  ScatterChart,
  Scatter,
} from "recharts";
import "katex/dist/katex.min.css";
import { InlineMath, BlockMath } from "react-katex";

// ─── Seeded PRNG (Mulberry32) ──────────────────────────────────────────────

function mulberry32(seed: number) {
  return function () {
    let t = (seed += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function seededNormal(rng: () => number): number {
  const u1 = rng();
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1 + 1e-10)) * Math.cos(2 * Math.PI * u2);
}

function seededBeta(rng: () => number, a: number, b: number): number {
  // Approximate via Kumaraswamy for shape; for small a,b use inverse CDF approach
  const samples = 20;
  let sum = 0;
  for (let i = 0; i < samples; i++) {
    sum += rng();
  }
  const u = sum / samples;
  // Better: use the mean + noise approach for Beta
  const mean = a / (a + b);
  const variance = (a * b) / ((a + b) * (a + b) * (a + b + 1));
  const sd = Math.sqrt(variance);
  const raw = mean + seededNormal(rng) * sd;
  return Math.max(0.001, Math.min(0.999, raw));
}

// ─── Generate E-Commerce Data ──────────────────────────────────────────────

interface DailyData {
  day: number;
  visitors_A: number;
  conversions_A: number;
  visitors_B: number;
  conversions_B: number;
  visitors_C: number;
  conversions_C: number;
}

const TRUE_RATES = { A: 0.032, B: 0.041, C: 0.038 };
const DESIGN_NAMES = { A: "Original", B: "Redesign Blau", C: "Redesign Grün" };
const DESIGN_COLORS = { A: "#6366f1", B: "#f59e0b", C: "#10b981" };

function generateData(): DailyData[] {
  const rng = mulberry32(42);
  const data: DailyData[] = [];
  for (let d = 1; d <= 30; d++) {
    const baseVisitors = 800 + Math.floor(seededNormal(rng) * 150);
    const dayOfWeek = d % 7;
    const weekendFactor = dayOfWeek === 0 || dayOfWeek === 6 ? 0.7 : 1.0;
    const vA = Math.max(50, Math.floor((baseVisitors / 3) * weekendFactor + seededNormal(rng) * 30));
    const vB = Math.max(50, Math.floor((baseVisitors / 3) * weekendFactor + seededNormal(rng) * 30));
    const vC = Math.max(50, Math.floor((baseVisitors / 3) * weekendFactor + seededNormal(rng) * 30));
    let cA = 0, cB = 0, cC = 0;
    for (let i = 0; i < vA; i++) if (rng() < TRUE_RATES.A) cA++;
    for (let i = 0; i < vB; i++) if (rng() < TRUE_RATES.B) cB++;
    for (let i = 0; i < vC; i++) if (rng() < TRUE_RATES.C) cC++;
    data.push({
      day: d,
      visitors_A: vA,
      conversions_A: cA,
      visitors_B: vB,
      conversions_B: cB,
      visitors_C: vC,
      conversions_C: cC,
    });
  }
  return data;
}

const DAILY_DATA = generateData();

function getTotals() {
  const totals = { A: { visitors: 0, conversions: 0 }, B: { visitors: 0, conversions: 0 }, C: { visitors: 0, conversions: 0 } };
  for (const d of DAILY_DATA) {
    totals.A.visitors += d.visitors_A; totals.A.conversions += d.conversions_A;
    totals.B.visitors += d.visitors_B; totals.B.conversions += d.conversions_B;
    totals.C.visitors += d.visitors_C; totals.C.conversions += d.conversions_C;
  }
  return totals;
}

const TOTALS = getTotals();

// ─── Beta Distribution PDF ────────────────────────────────────────────────

function logGamma(z: number): number {
  const c = [76.18009172947146, -86.50532032941677, 24.01409824083091,
    -1.231739572450155, 0.001208650973866179, -0.000005395239384953];
  let x = z;
  let y = z;
  let tmp = x + 5.5;
  tmp -= (x + 0.5) * Math.log(tmp);
  let ser = 1.000000000190015;
  for (let j = 0; j < 6; j++) ser += c[j] / ++y;
  return -tmp + Math.log(2.5066282746310005 * ser / x);
}

function betaPDF(x: number, a: number, b: number): number {
  if (x <= 0 || x >= 1) return 0;
  const logB = logGamma(a) + logGamma(b) - logGamma(a + b);
  return Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - logB);
}

function betaMean(a: number, b: number): number {
  return a / (a + b);
}

function betaVariance(a: number, b: number): number {
  return (a * b) / ((a + b) * (a + b) * (a + b + 1));
}

function betaHDI(a: number, b: number, credMass: number = 0.94): [number, number] {
  const n = 1000;
  const step = 1 / n;
  let cumulative = 0;
  const cdf: number[] = [];
  for (let i = 0; i <= n; i++) {
    const x = i * step;
    cumulative += betaPDF(x, a, b) * step;
    cdf.push(cumulative);
  }
  // Normalize
  for (let i = 0; i <= n; i++) cdf[i] /= cumulative;
  const tail = (1 - credMass) / 2;
  let lo = 0, hi = 1;
  for (let i = 0; i <= n; i++) {
    if (cdf[i] >= tail) { lo = i * step; break; }
  }
  for (let i = n; i >= 0; i--) {
    if (cdf[i] <= 1 - tail) { hi = i * step; break; }
  }
  return [lo, hi];
}

// ─── Monte Carlo comparison ───────────────────────────────────────────────

function mcComparison(
  aA: number, bA: number,
  aB: number, bB: number,
  aC: number, bC: number,
  nSamples: number = 50000
) {
  const rng = mulberry32(123);
  let bBeatA = 0, cBeatA = 0, bBeatC = 0, bestA = 0, bestB = 0, bestC = 0;
  const liftsBA: number[] = [];
  const liftsCA: number[] = [];
  for (let i = 0; i < nSamples; i++) {
    const sA = seededBeta(rng, aA, bA);
    const sB = seededBeta(rng, aB, bB);
    const sC = seededBeta(rng, aC, bC);
    if (sB > sA) bBeatA++;
    if (sC > sA) cBeatA++;
    if (sB > sC) bBeatC++;
    if (sA >= sB && sA >= sC) bestA++;
    else if (sB >= sA && sB >= sC) bestB++;
    else bestC++;
    liftsBA.push((sB - sA) / sA);
    liftsCA.push((sC - sA) / sA);
  }
  return {
    pBbeatsA: bBeatA / nSamples,
    pCbeatsA: cBeatA / nSamples,
    pBbeatsC: bBeatC / nSamples,
    pBestA: bestA / nSamples,
    pBestB: bestB / nSamples,
    pBestC: bestC / nSamples,
    meanLiftBA: liftsBA.reduce((a, b) => a + b, 0) / nSamples,
    meanLiftCA: liftsCA.reduce((a, b) => a + b, 0) / nSamples,
  };
}

// ─── Expected Loss ────────────────────────────────────────────────────────

function expectedLoss(
  aA: number, bA: number,
  aB: number, bB: number,
  aC: number, bC: number,
  revenuePerConversion: number,
  dailyVisitors: number,
  nSamples: number = 30000
) {
  const rng = mulberry32(456);
  let lossA = 0, lossB = 0, lossC = 0;
  for (let i = 0; i < nSamples; i++) {
    const sA = seededBeta(rng, aA, bA);
    const sB = seededBeta(rng, aB, bB);
    const sC = seededBeta(rng, aC, bC);
    const best = Math.max(sA, sB, sC);
    lossA += (best - sA) * revenuePerConversion * dailyVisitors;
    lossB += (best - sB) * revenuePerConversion * dailyVisitors;
    lossC += (best - sC) * revenuePerConversion * dailyVisitors;
  }
  return {
    lossA: lossA / nSamples,
    lossB: lossB / nSamples,
    lossC: lossC / nSamples,
  };
}

// ═══════════════════════════════════════════════════════════════════════════
// Main Component
// ═══════════════════════════════════════════════════════════════════════════

export default function RealWorldLesson() {
  const [activeTab, setActiveTab] = useState("problem");

  // Prior elicitation
  const [priorAlpha, setPriorAlpha] = useState(2);
  const [priorBeta, setPriorBeta] = useState(50);

  // Decision making
  const [revenuePerConversion, setRevenuePerConversion] = useState(45);
  const [dailyVisitors, setDailyVisitors] = useState(800);

  // EDA: days to include
  const [edaDays, setEdaDays] = useState(30);

  // ─── Derived: EDA ─────────────────────────────────────────────────────

  const edaData = useMemo(() => {
    const subset = DAILY_DATA.slice(0, edaDays);
    return subset.map((d) => ({
      day: d.day,
      rate_A: +(d.conversions_A / d.visitors_A * 100).toFixed(2),
      rate_B: +(d.conversions_B / d.visitors_B * 100).toFixed(2),
      rate_C: +(d.conversions_C / d.visitors_C * 100).toFixed(2),
    }));
  }, [edaDays]);

  const edaTotals = useMemo(() => {
    const subset = DAILY_DATA.slice(0, edaDays);
    const t = { A: { v: 0, c: 0 }, B: { v: 0, c: 0 }, C: { v: 0, c: 0 } };
    for (const d of subset) {
      t.A.v += d.visitors_A; t.A.c += d.conversions_A;
      t.B.v += d.visitors_B; t.B.c += d.conversions_B;
      t.C.v += d.visitors_C; t.C.c += d.conversions_C;
    }
    return t;
  }, [edaDays]);

  const edaBarData = useMemo(() => {
    const designs = ["A", "B", "C"] as const;
    return designs.map((k) => {
      const rate = edaTotals[k].c / edaTotals[k].v;
      const se = Math.sqrt(rate * (1 - rate) / edaTotals[k].v);
      return {
        name: DESIGN_NAMES[k],
        rate: +(rate * 100).toFixed(3),
        lower: +((rate - 1.96 * se) * 100).toFixed(3),
        upper: +((rate + 1.96 * se) * 100).toFixed(3),
        visitors: edaTotals[k].v,
        conversions: edaTotals[k].c,
      };
    });
  }, [edaTotals]);

  // ─── Derived: Posteriors ──────────────────────────────────────────────

  const posteriorParams = useMemo(() => {
    const designs = ["A", "B", "C"] as const;
    return Object.fromEntries(
      designs.map((k) => [
        k,
        {
          alpha: priorAlpha + TOTALS[k].conversions,
          beta: priorBeta + TOTALS[k].visitors - TOTALS[k].conversions,
        },
      ])
    ) as Record<"A" | "B" | "C", { alpha: number; beta: number }>;
  }, [priorAlpha, priorBeta]);

  const priorPdfData = useMemo(() => {
    const points: { x: number; prior: number }[] = [];
    for (let i = 0; i <= 200; i++) {
      const x = i / 2000; // 0 to 0.1
      points.push({
        x: +(x * 100).toFixed(2),
        prior: +betaPDF(x, priorAlpha, priorBeta).toFixed(4),
      });
    }
    return points;
  }, [priorAlpha, priorBeta]);

  const posteriorPdfData = useMemo(() => {
    const points: { x: number; A: number; B: number; C: number }[] = [];
    const p = posteriorParams;
    for (let i = 0; i <= 200; i++) {
      const x = i / 2000;
      points.push({
        x: +(x * 100).toFixed(2),
        A: +betaPDF(x, p.A.alpha, p.A.beta).toFixed(2),
        B: +betaPDF(x, p.B.alpha, p.B.beta).toFixed(2),
        C: +betaPDF(x, p.C.alpha, p.C.beta).toFixed(2),
      });
    }
    return points;
  }, [posteriorParams]);

  const comparison = useMemo(() => {
    const p = posteriorParams;
    return mcComparison(
      p.A.alpha, p.A.beta,
      p.B.alpha, p.B.beta,
      p.C.alpha, p.C.beta
    );
  }, [posteriorParams]);

  const posteriorSummary = useMemo(() => {
    const designs = ["A", "B", "C"] as const;
    return designs.map((k) => {
      const { alpha, beta } = posteriorParams[k];
      const mean = betaMean(alpha, beta);
      const hdi = betaHDI(alpha, beta, 0.94);
      return {
        design: k,
        name: DESIGN_NAMES[k],
        mean: +(mean * 100).toFixed(3),
        hdiLow: +(hdi[0] * 100).toFixed(3),
        hdiHigh: +(hdi[1] * 100).toFixed(3),
        alpha,
        beta,
      };
    });
  }, [posteriorParams]);

  // ─── Derived: Decision ────────────────────────────────────────────────

  const losses = useMemo(() => {
    const p = posteriorParams;
    return expectedLoss(
      p.A.alpha, p.A.beta,
      p.B.alpha, p.B.beta,
      p.C.alpha, p.C.beta,
      revenuePerConversion,
      dailyVisitors
    );
  }, [posteriorParams, revenuePerConversion, dailyVisitors]);

  const revenueData = useMemo(() => {
    const designs = ["A", "B", "C"] as const;
    return designs.map((k) => {
      const { alpha, beta } = posteriorParams[k];
      const mean = betaMean(alpha, beta);
      const hdi = betaHDI(alpha, beta, 0.94);
      return {
        name: DESIGN_NAMES[k],
        expectedDaily: +(mean * dailyVisitors * revenuePerConversion).toFixed(0),
        lowerDaily: +(hdi[0] * dailyVisitors * revenuePerConversion).toFixed(0),
        upperDaily: +(hdi[1] * dailyVisitors * revenuePerConversion).toFixed(0),
        expectedMonthly: +(mean * dailyVisitors * revenuePerConversion * 30).toFixed(0),
      };
    });
  }, [posteriorParams, revenuePerConversion, dailyVisitors]);

  const lossBarData = useMemo(() => [
    { name: DESIGN_NAMES.A, loss: +losses.lossA.toFixed(2) },
    { name: DESIGN_NAMES.B, loss: +losses.lossB.toFixed(2) },
    { name: DESIGN_NAMES.C, loss: +losses.lossC.toFixed(2) },
  ], [losses]);

  // ─── Cumulative conversion data ───────────────────────────────────────

  const cumulativeData = useMemo(() => {
    let cA = 0, vA = 0, cB = 0, vB = 0, cC = 0, vC = 0;
    return DAILY_DATA.map((d) => {
      cA += d.conversions_A; vA += d.visitors_A;
      cB += d.conversions_B; vB += d.visitors_B;
      cC += d.conversions_C; vC += d.visitors_C;
      return {
        day: d.day,
        A: +(cA / vA * 100).toFixed(3),
        B: +(cB / vB * 100).toFixed(3),
        C: +(cC / vC * 100).toFixed(3),
      };
    });
  }, []);

  // ─── Scatter data for EDA ─────────────────────────────────────────────

  const scatterData = useMemo(() => {
    return DAILY_DATA.slice(0, edaDays).flatMap((d) => [
      { visitors: d.visitors_A, conversions: d.conversions_A, design: "A" },
      { visitors: d.visitors_B, conversions: d.conversions_B, design: "B" },
      { visitors: d.visitors_C, conversions: d.conversions_C, design: "C" },
    ]);
  }, [edaDays]);

  const scatterA = scatterData.filter((d) => d.design === "A");
  const scatterB = scatterData.filter((d) => d.design === "B");
  const scatterC = scatterData.filter((d) => d.design === "C");

  // ═════════════════════════════════════════════════════════════════════════
  // Render
  // ═════════════════════════════════════════════════════════════════════════

  return (
    <div className="font-sans max-w-5xl mx-auto px-4 py-8 space-y-6">
      {/* Header */}
      <div className="text-center space-y-2">
        <Badge variant="secondary" className="text-sm">Lektion 10 — Capstone</Badge>
        <h1 className="text-4xl font-bold tracking-tight">Real-World Bayesian Analysis</h1>
        <p className="text-lg text-muted-foreground max-w-2xl mx-auto">
          E-Commerce Conversion Optimization — ein kompletter Bayesianischer Workflow
          von den Rohdaten bis zur Geschäftsentscheidung.
        </p>
      </div>

      <Separator />

      <Tabs value={activeTab} onValueChange={setActiveTab}>
        <TabsList className="grid grid-cols-4 lg:grid-cols-8 w-full">
          <TabsTrigger value="problem">Problem</TabsTrigger>
          <TabsTrigger value="eda">EDA</TabsTrigger>
          <TabsTrigger value="model">Modell</TabsTrigger>
          <TabsTrigger value="prior">Prior</TabsTrigger>
          <TabsTrigger value="posterior">Posterior</TabsTrigger>
          <TabsTrigger value="decision">Entscheidung</TabsTrigger>
          <TabsTrigger value="pipeline">Pipeline</TabsTrigger>
          <TabsTrigger value="checklist">Checklist</TabsTrigger>
        </TabsList>

        {/* ═══ TAB 1: The Business Problem ═══ */}
        <TabsContent value="problem">
          <Card>
            <CardHeader>
              <CardTitle>The Business Problem</CardTitle>
              <CardDescription>
                Warum Bayesianische Analyse für Conversion-Optimierung?
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <p>
                Ein Online-Shop verkauft Premium-Kaffee. Das Team hat drei verschiedene
                Designs für die Produktseite entwickelt und möchte wissen: <strong>Welches Design
                maximiert die Conversion-Rate?</strong>
              </p>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                {(["A", "B", "C"] as const).map((k) => (
                  <Card key={k} className="border-2" style={{ borderColor: DESIGN_COLORS[k] }}>
                    <CardHeader className="pb-2">
                      <CardTitle className="text-lg">{DESIGN_NAMES[k]}</CardTitle>
                    </CardHeader>
                    <CardContent className="text-sm space-y-1">
                      <p><strong>Besucher:</strong> {TOTALS[k].visitors.toLocaleString()}</p>
                      <p><strong>Conversions:</strong> {TOTALS[k].conversions}</p>
                      <p><strong>Rohrate:</strong> {(TOTALS[k].conversions / TOTALS[k].visitors * 100).toFixed(2)}%</p>
                    </CardContent>
                  </Card>
                ))}
              </div>
              <Separator />
              <div className="space-y-2">
                <h3 className="font-semibold text-lg">Warum nicht einfach Frequentistisch?</h3>
                <p>
                  Ein klassischer A/B-Test gibt dir nur einen p-Wert. Aber du brauchst mehr:
                </p>
                <ul className="list-disc pl-6 space-y-1">
                  <li>Wie <em>wahrscheinlich</em> ist es, dass B besser als A ist?</li>
                  <li>Wie <em>groß</em> ist der erwartete Unterschied?</li>
                  <li>Was ist der <em>erwartete Verlust</em>, wenn wir falsch entscheiden?</li>
                  <li>Können wir unsere <em>Vorkenntnisse</em> einbeziehen?</li>
                </ul>
                <p>
                  All das liefert die Bayesianische Analyse — und genau das bauen wir hier auf.
                </p>
              </div>
              <Card className="bg-muted/50">
                <CardContent className="pt-4">
                  <p className="text-sm">
                    <strong>Unser Workflow:</strong> Daten explorieren → Modell aufbauen →
                    Prior wählen → Posterior berechnen → Entscheidung treffen.
                    Jeder Tab entspricht einem Schritt.
                  </p>
                </CardContent>
              </Card>
            </CardContent>
          </Card>
        </TabsContent>

        {/* ═══ TAB 2: Exploratory Data Analysis ═══ */}
        <TabsContent value="eda">
          <Card>
            <CardHeader>
              <CardTitle>Exploratory Data Analysis</CardTitle>
              <CardDescription>
                30 Tage Daten — tägliche Conversion-Raten und Trends
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              <div className="space-y-2">
                <label className="text-sm font-medium">
                  Tage einbeziehen: <Badge variant="outline">{edaDays}</Badge>
                </label>
                <Slider
                  min={5}
                  max={30}
                  step={1}
                  value={[edaDays]}
                  onValueChange={(v: any) => setEdaDays(v[0])}
                />
              </div>

              <div>
                <h3 className="font-semibold mb-2">Tägliche Conversion-Raten (%)</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={edaData}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="day" tickFormatter={(v: any) => `Tag ${v}`} />
                      <YAxis tickFormatter={(v: any) => `${v}%`} />
                      <Tooltip
                        formatter={(value: any, name: any) => [`${value}%`, name]}
                        labelFormatter={(label: any) => `Tag ${label}`}
                      />
                      <Legend />
                      <Line type="monotone" dataKey="rate_A" name={DESIGN_NAMES.A} stroke={DESIGN_COLORS.A} strokeWidth={2} dot={false} isAnimationActive={false} />
                      <Line type="monotone" dataKey="rate_B" name={DESIGN_NAMES.B} stroke={DESIGN_COLORS.B} strokeWidth={2} dot={false} isAnimationActive={false} />
                      <Line type="monotone" dataKey="rate_C" name={DESIGN_NAMES.C} stroke={DESIGN_COLORS.C} strokeWidth={2} dot={false} isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div>
                <h3 className="font-semibold mb-2">Gesamte Conversion-Rate mit 95%-Konfidenzintervall</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={edaBarData}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="name" />
                      <YAxis tickFormatter={(v: any) => `${v}%`} domain={[0, 6]} />
                      <Tooltip
                        formatter={(value: any, name: any) => [`${value}%`, name]}
                        labelFormatter={(label: any) => label}
                      />
                      <Bar dataKey="rate" name="Rate" fill="#6366f1" isAnimationActive={false} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="grid grid-cols-3 gap-2 mt-2 text-sm text-center">
                  {edaBarData.map((d) => (
                    <div key={d.name} className="bg-muted/50 rounded p-2">
                      <p className="font-medium">{d.name}</p>
                      <p>{d.rate}% [{d.lower}%, {d.upper}%]</p>
                      <p className="text-muted-foreground">{d.visitors} Besucher, {d.conversions} Conv.</p>
                    </div>
                  ))}
                </div>
              </div>

              <div>
                <h3 className="font-semibold mb-2">Besucher vs. Conversions (Scatter)</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis type="number" dataKey="visitors" name="Besucher" tickFormatter={(v: any) => `${v}`} />
                      <YAxis type="number" dataKey="conversions" name="Conversions" tickFormatter={(v: any) => `${v}`} />
                      <Tooltip formatter={(value: any, name: any) => [value, name]} labelFormatter={(label: any) => `${label}`} />
                      <Legend />
                      <Scatter name={DESIGN_NAMES.A} data={scatterA} fill={DESIGN_COLORS.A} isAnimationActive={false} />
                      <Scatter name={DESIGN_NAMES.B} data={scatterB} fill={DESIGN_COLORS.B} isAnimationActive={false} />
                      <Scatter name={DESIGN_NAMES.C} data={scatterC} fill={DESIGN_COLORS.C} isAnimationActive={false} />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <Card className="bg-muted/50">
                <CardContent className="pt-4 text-sm space-y-1">
                  <p><strong>Beobachtungen:</strong></p>
                  <ul className="list-disc pl-5 space-y-1">
                    <li>Die täglichen Raten schwanken stark — einzelne Tage sind nicht aussagekräftig.</li>
                    <li>Redesign Blau scheint tendenziell höher zu liegen, aber die Konfidenzintervalle überlappen.</li>
                    <li>Wir brauchen ein Modell, um die Unsicherheit richtig zu quantifizieren.</li>
                  </ul>
                </CardContent>
              </Card>
            </CardContent>
          </Card>
        </TabsContent>

        {/* ═══ TAB 3: Building the Model ═══ */}
        <TabsContent value="model">
          <Card>
            <CardHeader>
              <CardTitle>Building the Model</CardTitle>
              <CardDescription>
                Ein hierarchisches Beta-Binomial-Modell für Conversion-Raten
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <p>
                Jeder Besucher entscheidet sich: kaufen oder nicht. Das ist ein
                Bernoulli-Experiment. Bei <InlineMath math="n" /> Besuchern und <InlineMath math="k" /> Conversions
                folgt die Likelihood einer <strong>Binomialverteilung</strong>:
              </p>
              <BlockMath math="k_i \sim \text{Binomial}(n_i, \theta_i)" />
              <p>
                Jedes Design <InlineMath math="i" /> hat seine eigene Conversion-Rate{" "}
                <InlineMath math="\theta_i" />. Für den Prior wählen wir eine{" "}
                <strong>Beta-Verteilung</strong>, weil sie konjugiert zur Binomialverteilung ist:
              </p>
              <BlockMath math="\theta_i \sim \text{Beta}(\alpha, \beta)" />
              <p>
                Die <strong>hierarchische Struktur</strong> bedeutet: Alle Designs teilen sich
                denselben Prior. Das macht Sinn, weil alle Designs auf derselben Website laufen
                und ähnliche Conversion-Raten erwarten lassen.
              </p>
              <Separator />
              <h3 className="font-semibold text-lg">Der Posterior</h3>
              <p>
                Dank Konjugation ist der Posterior analytisch berechenbar:
              </p>
              <BlockMath math="\theta_i \mid \text{Daten} \sim \text{Beta}(\alpha + k_i, \beta + n_i - k_i)" />
              <p>
                Das ist ein riesiger Vorteil: Kein MCMC nötig für dieses Modell! Aber
                in der Praxis verwenden wir trotzdem PyMC, weil:
              </p>
              <ul className="list-disc pl-6 space-y-1">
                <li>Das Modell leicht erweitert werden kann (z.B. zeitliche Trends)</li>
                <li>Die Modellüberprüfung (Posterior Predictive Checks) automatisch funktioniert</li>
                <li>Der gleiche Workflow für komplexere Modelle gilt</li>
              </ul>
              <Separator />
              <h3 className="font-semibold text-lg">Kumulative Conversion-Rate</h3>
              <p className="text-sm text-muted-foreground mb-2">
                Wie sich die beobachtete Rate stabilisiert, wenn mehr Daten eintreffen:
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={cumulativeData}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="day" tickFormatter={(v: any) => `Tag ${v}`} />
                    <YAxis tickFormatter={(v: any) => `${v}%`} domain={[1, 6]} />
                    <Tooltip
                      formatter={(value: any, name: any) => [`${value}%`, name]}
                      labelFormatter={(label: any) => `Tag ${label}`}
                    />
                    <Legend />
                    <Line type="monotone" dataKey="A" name={DESIGN_NAMES.A} stroke={DESIGN_COLORS.A} strokeWidth={2} isAnimationActive={false} />
                    <Line type="monotone" dataKey="B" name={DESIGN_NAMES.B} stroke={DESIGN_COLORS.B} strokeWidth={2} isAnimationActive={false} />
                    <Line type="monotone" dataKey="C" name={DESIGN_NAMES.C} stroke={DESIGN_COLORS.C} strokeWidth={2} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <Card className="bg-muted/50">
                <CardContent className="pt-4 text-sm">
                  <p>
                    <strong>Schritt-für-Schritt:</strong> Daten (Binomial) → Prior (Beta) →
                    Posterior (Beta) → Vergleich (Monte Carlo). Im nächsten Tab wählst du den Prior.
                  </p>
                </CardContent>
              </Card>
            </CardContent>
          </Card>
        </TabsContent>

        {/* ═══ TAB 4: Prior Elicitation ═══ */}
        <TabsContent value="prior">
          <Card>
            <CardHeader>
              <CardTitle>Prior Elicitation</CardTitle>
              <CardDescription>
                Deine Vorüberzeugung über E-Commerce Conversion-Raten
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              <p>
                Der Prior drückt aus, was wir <em>vor</em> dem Experiment über Conversion-Raten
                wissen. Typische E-Commerce-Raten liegen bei 2–5%. Stelle die Parameter so ein,
                dass der Prior deine Erwartung widerspiegelt.
              </p>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <div className="space-y-3">
                  <label className="text-sm font-medium">
                    Alpha (Pseudo-Conversions): <Badge variant="outline">{priorAlpha}</Badge>
                  </label>
                  <Slider
                    min={1}
                    max={20}
                    step={0.5}
                    value={[priorAlpha]}
                    onValueChange={(v: any) => setPriorAlpha(v[0])}
                  />
                  <label className="text-sm font-medium">
                    Beta (Pseudo-Nicht-Conversions): <Badge variant="outline">{priorBeta}</Badge>
                  </label>
                  <Slider
                    min={10}
                    max={200}
                    step={1}
                    value={[priorBeta]}
                    onValueChange={(v: any) => setPriorBeta(v[0])}
                  />
                </div>
                <div className="space-y-1 text-sm bg-muted/50 rounded p-4">
                  <p><strong>Prior-Zusammenfassung:</strong></p>
                  <p>Erwartete Rate: <InlineMath math={`${(priorAlpha / (priorAlpha + priorBeta) * 100).toFixed(2)}\\%`} /></p>
                  <p>Prior-Stärke: <InlineMath math={`${(priorAlpha + priorBeta).toFixed(0)}`} /> Pseudo-Beobachtungen</p>
                  <p>95%-Intervall: <InlineMath math={`[${(betaHDI(priorAlpha, priorBeta, 0.95)[0] * 100).toFixed(1)}\\%, ${(betaHDI(priorAlpha, priorBeta, 0.95)[1] * 100).toFixed(1)}\\%]`} /></p>
                  <Separator className="my-2" />
                  <p className="text-muted-foreground">
                    Ein stärkerer Prior (größere Werte) bedeutet, dass du dir sicherer bist.
                    Bei ~{TOTALS.A.visitors} Besuchern pro Design wird der Prior schnell von den Daten dominiert.
                  </p>
                </div>
              </div>

              <div>
                <h3 className="font-semibold mb-2">Prior-Verteilung</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={priorPdfData}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="x" tickFormatter={(v: any) => `${v}%`} />
                      <YAxis tickFormatter={(v: any) => `${v}`} />
                      <Tooltip
                        formatter={(value: any, name: any) => [value, name]}
                        labelFormatter={(label: any) => `${label}%`}
                      />
                      <Area type="monotone" dataKey="prior" name="Prior-Dichte" fill="#a78bfa" stroke="#7c3aed" fillOpacity={0.3} isAnimationActive={false} />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <Card className="bg-muted/50">
                <CardContent className="pt-4 text-sm space-y-2">
                  <p><strong>Interpretation:</strong></p>
                  <BlockMath math={`\\text{Beta}(${priorAlpha}, ${priorBeta}) \\implies E[\\theta] = ${(priorAlpha / (priorAlpha + priorBeta) * 100).toFixed(2)}\\%`} />
                  <p>
                    Stell dir vor, du hättest bereits {priorAlpha.toFixed(0)} Conversions bei{" "}
                    {(priorAlpha + priorBeta).toFixed(0)} Besuchern gesehen. Das ist dein
                    &quot;Pseudo-Datensatz&quot; aus Vorwissen.
                  </p>
                </CardContent>
              </Card>
            </CardContent>
          </Card>
        </TabsContent>

        {/* ═══ TAB 5: Posterior Analysis ═══ */}
        <TabsContent value="posterior">
          <Card>
            <CardHeader>
              <CardTitle>Posterior Analysis</CardTitle>
              <CardDescription>
                Die aktualisierten Überzeugungen nach Beobachtung der Daten
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              <div>
                <h3 className="font-semibold mb-2">Posterior-Verteilungen der Conversion-Raten</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={posteriorPdfData}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="x" tickFormatter={(v: any) => `${v}%`} />
                      <YAxis tickFormatter={(v: any) => `${v}`} />
                      <Tooltip
                        formatter={(value: any, name: any) => [value, name]}
                        labelFormatter={(label: any) => `${label}%`}
                      />
                      <Legend />
                      <Area type="monotone" dataKey="A" name={DESIGN_NAMES.A} fill={DESIGN_COLORS.A} stroke={DESIGN_COLORS.A} fillOpacity={0.2} isAnimationActive={false} />
                      <Area type="monotone" dataKey="B" name={DESIGN_NAMES.B} fill={DESIGN_COLORS.B} stroke={DESIGN_COLORS.B} fillOpacity={0.2} isAnimationActive={false} />
                      <Area type="monotone" dataKey="C" name={DESIGN_NAMES.C} fill={DESIGN_COLORS.C} stroke={DESIGN_COLORS.C} fillOpacity={0.2} isAnimationActive={false} />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                {posteriorSummary.map((s) => (
                  <Card key={s.design} className="border-2" style={{ borderColor: DESIGN_COLORS[s.design as keyof typeof DESIGN_COLORS] }}>
                    <CardContent className="pt-4 text-sm space-y-1">
                      <p className="font-semibold">{s.name}</p>
                      <p>Posterior-Mittel: <strong>{s.mean}%</strong></p>
                      <p>94%-HDI: [{s.hdiLow}%, {s.hdiHigh}%]</p>
                      <p className="text-muted-foreground text-xs">
                        Beta({s.alpha}, {s.beta})
                      </p>
                    </CardContent>
                  </Card>
                ))}
              </div>

              <Separator />

              <div className="space-y-3">
                <h3 className="font-semibold text-lg">Paarweise Vergleiche (Monte Carlo)</h3>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <Card>
                    <CardContent className="pt-4 text-sm space-y-2">
                      <p className="font-medium">Redesign Blau vs. Original</p>
                      <p>P(Blau &gt; Original): <strong>{(comparison.pBbeatsA * 100).toFixed(1)}%</strong></p>
                      <p>Erwarteter Lift: <strong>{(comparison.meanLiftBA * 100).toFixed(1)}%</strong></p>
                    </CardContent>
                  </Card>
                  <Card>
                    <CardContent className="pt-4 text-sm space-y-2">
                      <p className="font-medium">Redesign Grün vs. Original</p>
                      <p>P(Grün &gt; Original): <strong>{(comparison.pCbeatsA * 100).toFixed(1)}%</strong></p>
                      <p>Erwarteter Lift: <strong>{(comparison.meanLiftCA * 100).toFixed(1)}%</strong></p>
                    </CardContent>
                  </Card>
                </div>

                <Card className="bg-muted/50">
                  <CardContent className="pt-4 text-sm space-y-2">
                    <p className="font-medium">Wahrscheinlichkeit, das beste Design zu sein:</p>
                    <div className="flex gap-4">
                      <Badge style={{ backgroundColor: DESIGN_COLORS.A }}>{DESIGN_NAMES.A}: {(comparison.pBestA * 100).toFixed(1)}%</Badge>
                      <Badge style={{ backgroundColor: DESIGN_COLORS.B }}>{DESIGN_NAMES.B}: {(comparison.pBestB * 100).toFixed(1)}%</Badge>
                      <Badge style={{ backgroundColor: DESIGN_COLORS.C }}>{DESIGN_NAMES.C}: {(comparison.pBestC * 100).toFixed(1)}%</Badge>
                    </div>
                    <p className="text-muted-foreground mt-2">
                      Diese Wahrscheinlichkeiten kommen aus {(50000).toLocaleString()} Monte-Carlo-Samples
                      der Posterior-Verteilungen. Sie summieren sich zu 100%.
                    </p>
                  </CardContent>
                </Card>
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        {/* ═══ TAB 6: Decision Making ═══ */}
        <TabsContent value="decision">
          <Card>
            <CardHeader>
              <CardTitle>Decision Making</CardTitle>
              <CardDescription>
                Expected Loss und geschäftliche Auswirkungen
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              <p>
                Die Posterior-Wahrscheinlichkeiten allein reichen nicht für eine Entscheidung.
                Wir müssen den <strong>erwarteten Verlust</strong> in Euro berechnen.
              </p>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <div className="space-y-3">
                  <label className="text-sm font-medium">
                    Umsatz pro Conversion (€): <Badge variant="outline">{revenuePerConversion}€</Badge>
                  </label>
                  <Slider
                    min={10}
                    max={200}
                    step={5}
                    value={[revenuePerConversion]}
                    onValueChange={(v: any) => setRevenuePerConversion(v[0])}
                  />
                  <label className="text-sm font-medium">
                    Tägliche Besucher: <Badge variant="outline">{dailyVisitors}</Badge>
                  </label>
                  <Slider
                    min={200}
                    max={5000}
                    step={100}
                    value={[dailyVisitors]}
                    onValueChange={(v: any) => setDailyVisitors(v[0])}
                  />
                </div>
                <div className="bg-muted/50 rounded p-4 text-sm space-y-1">
                  <p><strong>Geschäftsparameter:</strong></p>
                  <p>Bei {dailyVisitors} Besuchern/Tag und {revenuePerConversion}€/Conversion:</p>
                  <BlockMath math={`\\text{Tagesumsatz} = \\theta \\times ${dailyVisitors} \\times ${revenuePerConversion}€`} />
                </div>
              </div>

              <div>
                <h3 className="font-semibold mb-2">Erwarteter täglicher Verlust (€) bei Wahl jedes Designs</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={lossBarData}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="name" />
                      <YAxis tickFormatter={(v: any) => `${v}€`} />
                      <Tooltip
                        formatter={(value: any, name: any) => [`${Number(value).toFixed(2)}€`, name]}
                        labelFormatter={(label: any) => label}
                      />
                      <Bar dataKey="loss" name="Erwarteter Verlust" fill="#ef4444" isAnimationActive={false} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <p className="text-sm text-muted-foreground mt-1">
                  Der erwartete Verlust ist der durchschnittliche Umsatz, den du <em>verpasst</em>,
                  wenn du nicht das beste Design wählst.
                </p>
              </div>

              <div>
                <h3 className="font-semibold mb-2">Erwarteter Umsatz pro Design</h3>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                  {revenueData.map((r, i) => (
                    <Card key={r.name} className="border-2" style={{
                      borderColor: [DESIGN_COLORS.A, DESIGN_COLORS.B, DESIGN_COLORS.C][i],
                    }}>
                      <CardContent className="pt-4 text-sm space-y-1">
                        <p className="font-semibold">{r.name}</p>
                        <p>Täglich: <strong>{r.expectedDaily.toLocaleString()}€</strong></p>
                        <p className="text-muted-foreground">
                          [{r.lowerDaily.toLocaleString()}€ – {r.upperDaily.toLocaleString()}€]
                        </p>
                        <Separator className="my-1" />
                        <p>Monatlich: <strong>{r.expectedMonthly.toLocaleString()}€</strong></p>
                      </CardContent>
                    </Card>
                  ))}
                </div>
              </div>

              <Card className="bg-green-50 dark:bg-green-950/30 border-green-200 dark:border-green-800">
                <CardContent className="pt-4 text-sm space-y-2">
                  <p className="font-semibold text-green-800 dark:text-green-200">Empfehlung</p>
                  <p>
                    {comparison.pBestB > comparison.pBestA && comparison.pBestB > comparison.pBestC
                      ? `Redesign Blau hat mit ${(comparison.pBestB * 100).toFixed(1)}% die höchste Wahrscheinlichkeit,
                         das beste Design zu sein. Der erwartete Verlust bei Wahl von Blau beträgt nur ${losses.lossB.toFixed(2)}€/Tag.`
                      : comparison.pBestC > comparison.pBestA
                      ? `Redesign Grün zeigt mit ${(comparison.pBestC * 100).toFixed(1)}% die höchste Wahrscheinlichkeit.`
                      : `Das Original bleibt mit ${(comparison.pBestA * 100).toFixed(1)}% das wahrscheinlich beste Design.`}
                  </p>
                  <p className="text-muted-foreground">
                    Eine Entscheidungsregel: Wechsle das Design, wenn der erwartete Verlust der
                    aktuellen Option größer als ein Schwellenwert (z.B. 5€/Tag) ist.
                  </p>
                </CardContent>
              </Card>
            </CardContent>
          </Card>
        </TabsContent>

        {/* ═══ TAB 7: Full PyMC Pipeline ═══ */}
        <TabsContent value="pipeline">
          <Card>
            <CardHeader>
              <CardTitle>The Full PyMC Pipeline</CardTitle>
              <CardDescription>
                Kompletter Code von Datenaufbereitung bis Entscheidung
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <p>
                Hier ist der vollständige PyMC-Code, der die interaktive Analyse oben repliziert.
                Du kannst ihn direkt in einem Jupyter Notebook verwenden.
              </p>

              <div className="space-y-4">
                <Card className="bg-zinc-950 text-zinc-100">
                  <CardContent className="pt-4">
                    <pre className="text-xs overflow-x-auto whitespace-pre"><code>{`import pymc as pm
import numpy as np
import arviz as az
import pandas as pd

# ─── 1. Daten vorbereiten ───────────────────────────
data = {
    "design": ["Original", "Redesign Blau", "Redesign Grün"],
    "visitors": [${TOTALS.A.visitors}, ${TOTALS.B.visitors}, ${TOTALS.C.visitors}],
    "conversions": [${TOTALS.A.conversions}, ${TOTALS.B.conversions}, ${TOTALS.C.conversions}],
}
df = pd.DataFrame(data)
print(df)
print(f"Conversion-Raten: {df['conversions']/df['visitors']*100}")`}</code></pre>
                  </CardContent>
                </Card>

                <Card className="bg-zinc-950 text-zinc-100">
                  <CardContent className="pt-4">
                    <pre className="text-xs overflow-x-auto whitespace-pre"><code>{`# ─── 2. Modell definieren ───────────────────────────
with pm.Model() as conversion_model:
    # Gemeinsamer Prior für alle Designs
    alpha_prior = ${priorAlpha}
    beta_prior = ${priorBeta}

    # Conversion-Rate pro Design
    theta = pm.Beta("theta", alpha=alpha_prior, beta=beta_prior,
                    shape=3)

    # Likelihood
    obs = pm.Binomial("obs", n=df["visitors"].values,
                      p=theta,
                      observed=df["conversions"].values)

    # ─── 3. Sampling ────────────────────────────────
    trace = pm.sample(4000, tune=2000, random_seed=42,
                      return_inferencedata=True)`}</code></pre>
                  </CardContent>
                </Card>

                <Card className="bg-zinc-950 text-zinc-100">
                  <CardContent className="pt-4">
                    <pre className="text-xs overflow-x-auto whitespace-pre"><code>{`# ─── 4. Ergebnisse analysieren ──────────────────────
az.summary(trace, var_names=["theta"],
           hdi_prob=0.94)

# Posterior Predictive Check
with conversion_model:
    ppc = pm.sample_posterior_predictive(trace)
az.plot_ppc(ppc)`}</code></pre>
                  </CardContent>
                </Card>

                <Card className="bg-zinc-950 text-zinc-100">
                  <CardContent className="pt-4">
                    <pre className="text-xs overflow-x-auto whitespace-pre"><code>{`# ─── 5. Vergleiche & Entscheidung ───────────────────
posterior_theta = trace.posterior["theta"].values
# Reshape: (chains, draws, designs) -> (samples, designs)
samples = posterior_theta.reshape(-1, 3)

# P(Blau > Original)
p_b_beats_a = (samples[:, 1] > samples[:, 0]).mean()
print(f"P(Blau > Original) = {p_b_beats_a:.3f}")

# P(Grün > Original)
p_c_beats_a = (samples[:, 2] > samples[:, 0]).mean()
print(f"P(Grün > Original) = {p_c_beats_a:.3f}")

# Expected Lift
lift_ba = ((samples[:, 1] - samples[:, 0]) / samples[:, 0]).mean()
print(f"Erwarteter Lift (Blau): {lift_ba*100:.1f}%")

# Expected Loss (€ pro Tag)
revenue_per_conv = ${revenuePerConversion}
daily_visitors = ${dailyVisitors}
best = samples.max(axis=1, keepdims=True)
loss = (best - samples) * revenue_per_conv * daily_visitors
print(f"\\nErwarteter Verlust pro Tag:")
for i, name in enumerate(df["design"]):
    print(f"  {name}: {loss[:, i].mean():.2f}€")`}</code></pre>
                  </CardContent>
                </Card>
              </div>

              <Card className="bg-muted/50">
                <CardContent className="pt-4 text-sm">
                  <p>
                    <strong>Hinweis:</strong> In der Praxis würdest du zusätzlich Posterior Predictive
                    Checks, Konvergenz-Diagnostik (R-hat, ESS) und Sensitivitätsanalysen für die
                    Prior-Wahl durchführen. Nutze dafür <code>az.plot_trace()</code>,{" "}
                    <code>az.plot_forest()</code> und <code>az.loo()</code>.
                  </p>
                </CardContent>
              </Card>
            </CardContent>
          </Card>
        </TabsContent>

        {/* ═══ TAB 8: Bayesian Workflow Checklist ═══ */}
        <TabsContent value="checklist">
          <Card>
            <CardHeader>
              <CardTitle>Bayesian Workflow Checklist</CardTitle>
              <CardDescription>
                Zusammenfassung der 10-Lektionen-Reise
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              <p>
                Du hast alle 10 Lektionen abgeschlossen! Hier ist eine Zusammenfassung der
                wichtigsten Konzepte und Prinzipien, die du gelernt hast.
              </p>

              <div className="space-y-3">
                {[
                  { num: 1, title: "Bayes-Theorem", desc: "P(θ|D) ∝ P(D|θ) · P(θ) — Die Grundformel allen Bayesianischen Denkens.", badge: "Fundament" },
                  { num: 2, title: "Verteilungen", desc: "Normal, Beta, Binomial, Poisson — die Bausteine probabilistischer Modelle.", badge: "Fundament" },
                  { num: 3, title: "Erstes PyMC-Modell", desc: "pm.Model(), pm.sample() — der praktische Einstieg in probabilistisches Programmieren.", badge: "Praxis" },
                  { num: 4, title: "MCMC Sampling", desc: "Metropolis, NUTS, Konvergenz-Diagnostik — wie der Computer Posterior-Samples erzeugt.", badge: "Algorithmen" },
                  { num: 5, title: "Hierarchische Modelle", desc: "Partial Pooling, Shrinkage — Information zwischen Gruppen teilen.", badge: "Modellierung" },
                  { num: 6, title: "Lineare Regression", desc: "Bayesianische Regression mit Unsicherheit in allen Parametern.", badge: "Modellierung" },
                  { num: 7, title: "Modellvergleich", desc: "WAIC, LOO-CV, Bayes-Faktoren — welches Modell passt am besten?", badge: "Bewertung" },
                  { num: 8, title: "Generative Modelle", desc: "Prior Predictive Checks, Posterior Predictive Checks — Modelle von innen verstehen.", badge: "Workflow" },
                  { num: 9, title: "GLMs", desc: "Logistische Regression, Poisson-Regression — über lineare Modelle hinaus.", badge: "Erweiterung" },
                  { num: 10, title: "Real-World Projekt", desc: "Kompletter Workflow: EDA → Modell → Prior → Posterior → Entscheidung.", badge: "Capstone" },
                ].map((lesson) => (
                  <Card key={lesson.num} className={lesson.num === 10 ? "border-2 border-primary" : ""}>
                    <CardContent className="pt-4 flex items-start gap-4">
                      <div className="flex-shrink-0 w-10 h-10 rounded-full bg-primary/10 flex items-center justify-center font-bold text-primary">
                        {lesson.num}
                      </div>
                      <div className="flex-1">
                        <div className="flex items-center gap-2 mb-1">
                          <p className="font-semibold">{lesson.title}</p>
                          <Badge variant="secondary" className="text-xs">{lesson.badge}</Badge>
                        </div>
                        <p className="text-sm text-muted-foreground">{lesson.desc}</p>
                      </div>
                    </CardContent>
                  </Card>
                ))}
              </div>

              <Separator />

              <div className="space-y-3">
                <h3 className="font-semibold text-lg">Die 7 Prinzipien des Bayesianischen Workflows</h3>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {[
                    { title: "1. Denke generativ", text: "Beschreibe, wie die Daten entstanden sein könnten." },
                    { title: "2. Wähle informative Priors", text: "Nutze Domänenwissen; schwache Priors sind selten ideal." },
                    { title: "3. Prüfe vor dem Fitten", text: "Prior Predictive Checks zeigen, ob das Modell sinnvoll ist." },
                    { title: "4. Diagnostiziere die Inferenz", text: "R-hat, ESS, Traceplots — vertraue keinen schlechten Samples." },
                    { title: "5. Prüfe nach dem Fitten", text: "Posterior Predictive Checks: Kann das Modell die Daten reproduzieren?" },
                    { title: "6. Vergleiche Modelle", text: "LOO-CV statt Bauchgefühl. Einfacheres Modell bei ähnlicher Passung." },
                    { title: "7. Entscheide quantitativ", text: "Expected Loss, nicht p-Werte. Kosten und Nutzen einbeziehen." },
                  ].map((p) => (
                    <Card key={p.title} className="bg-muted/50">
                      <CardContent className="pt-4 text-sm">
                        <p className="font-medium">{p.title}</p>
                        <p className="text-muted-foreground">{p.text}</p>
                      </CardContent>
                    </Card>
                  ))}
                </div>
              </div>

              <Card className="bg-primary/5 border-primary/20">
                <CardContent className="pt-4 space-y-2">
                  <p className="font-semibold text-lg">Herzlichen Glückwunsch!</p>
                  <p>
                    Du hast den kompletten Kurs abgeschlossen. Du kannst jetzt:
                  </p>
                  <ul className="list-disc pl-6 space-y-1 text-sm">
                    <li>Bayesianische Modelle in PyMC formulieren und fitten</li>
                    <li>Prior-Elicitation und Sensitivitätsanalyse durchführen</li>
                    <li>Ergebnisse interpretieren und kommunizieren</li>
                    <li>Datengetriebene Entscheidungen mit quantifizierter Unsicherheit treffen</li>
                  </ul>
                  <p className="text-sm text-muted-foreground mt-2">
                    Der nächste Schritt: Wende diesen Workflow auf deine eigenen Daten an.
                    Starte mit einem einfachen Modell und erweitere es schrittweise.
                  </p>
                </CardContent>
              </Card>
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>
    </div>
  );
}
