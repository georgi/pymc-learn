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
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
  ReferenceArea,
} from "recharts";
import "katex/dist/katex.min.css";
import { InlineMath, BlockMath } from "react-katex";

// ─── Beta Distribution Utilities ────────────────────────────────────────────

function lnGamma(z: number): number {
  // Lanczos approximation
  const g = 7;
  const c = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028,
    771.32342877765313, -176.61502916214059, 12.507343278686905,
    -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (z < 0.5) {
    return (
      Math.log(Math.PI / Math.sin(Math.PI * z)) - lnGamma(1 - z)
    );
  }
  z -= 1;
  let x = c[0];
  for (let i = 1; i < g + 2; i++) {
    x += c[i] / (z + i);
  }
  const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

function betaPdf(x: number, a: number, b: number): number {
  if (x <= 0 || x >= 1) return 0;
  const lnB = lnGamma(a) + lnGamma(b) - lnGamma(a + b);
  return Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - lnB);
}

// Simple seeded PRNG (xorshift128+) for reproducible sampling
function createRng(seed: number) {
  let s0 = seed | 0 || 1;
  let s1 = (seed * 2654435761) | 0 || 1;
  return function next(): number {
    let x = s0;
    const y = s1;
    s0 = y;
    x ^= x << 23;
    x ^= x >> 17;
    x ^= y;
    x ^= y >> 26;
    s1 = x;
    return ((s0 + s1) >>> 0) / 4294967296;
  };
}

// Sample from Beta distribution using Johnk's algorithm
function sampleBeta(
  alpha: number,
  beta: number,
  n: number,
  seed: number
): number[] {
  const rng = createRng(seed);
  const samples: number[] = [];

  // For alpha,beta >= 1, use rejection sampling with the standard method
  // For general case, use Johnk's method for small params, otherwise gamma ratio
  for (let i = 0; i < n; i++) {
    samples.push(sampleBetaSingle(alpha, beta, rng));
  }
  return samples;
}

function sampleGammaSingle(shape: number, rng: () => number): number {
  // Marsaglia and Tsang's method for shape >= 1
  if (shape < 1) {
    const u = rng();
    return sampleGammaSingle(shape + 1, rng) * Math.pow(u, 1 / shape);
  }
  const d = shape - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  while (true) {
    let x: number, v: number;
    do {
      // Box-Muller for normal sample
      const u1 = rng();
      const u2 = rng();
      x = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      v = 1 + c * x;
    } while (v <= 0);
    v = v * v * v;
    const u = rng();
    if (u < 1 - 0.0331 * (x * x) * (x * x)) return d * v;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

function sampleBetaSingle(
  alpha: number,
  beta: number,
  rng: () => number
): number {
  const x = sampleGammaSingle(alpha, rng);
  const y = sampleGammaSingle(beta, rng);
  return x / (x + y);
}

// Build histogram data from samples
function buildHistogram(
  samples: number[],
  bins: number,
  rangeMin: number,
  rangeMax: number
): { x: number; y: number }[] {
  const binWidth = (rangeMax - rangeMin) / bins;
  const counts = new Array(bins).fill(0);
  for (const s of samples) {
    const idx = Math.floor((s - rangeMin) / binWidth);
    if (idx >= 0 && idx < bins) counts[idx]++;
  }
  const total = samples.length;
  return counts.map((c, i) => ({
    x: rangeMin + (i + 0.5) * binWidth,
    y: c / (total * binWidth), // density
  }));
}

// Generate PDF curve data
function betaPdfCurve(
  a: number,
  b: number,
  steps: number = 200
): { x: number; y: number }[] {
  const data: { x: number; y: number }[] = [];
  for (let i = 0; i <= steps; i++) {
    const x = i / steps;
    data.push({ x, y: betaPdf(x, a, b) });
  }
  return data;
}

// ─── Chi-squared test helper ────────────────────────────────────────────────

function chiSquaredPValue(
  convA: number,
  visA: number,
  convB: number,
  visB: number
): number {
  const noConvA = visA - convA;
  const noConvB = visB - convB;
  const total = visA + visB;
  const totalConv = convA + convB;
  const totalNoConv = noConvA + noConvB;

  // Expected values
  const eConvA = (visA * totalConv) / total;
  const eNoConvA = (visA * totalNoConv) / total;
  const eConvB = (visB * totalConv) / total;
  const eNoConvB = (visB * totalNoConv) / total;

  const chi2 =
    Math.pow(convA - eConvA, 2) / eConvA +
    Math.pow(noConvA - eNoConvA, 2) / eNoConvA +
    Math.pow(convB - eConvB, 2) / eConvB +
    Math.pow(noConvB - eNoConvB, 2) / eNoConvB;

  // Approximate p-value for chi2 with 1 df using survival function
  // P(X > x) for chi-squared(1) = 2 * (1 - Phi(sqrt(x)))
  const z = Math.sqrt(chi2);
  // Approximation of 1 - Phi(z) using Abramowitz and Stegun
  const t = 1 / (1 + 0.2316419 * z);
  const d = 0.3989422804014327; // 1/sqrt(2*pi)
  const p =
    d *
    Math.exp((-z * z) / 2) *
    (t *
      (0.319381530 +
        t *
          (-0.356563782 +
            t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))));
  return 2 * p; // two-tailed but chi-squared is one-tailed for this, so just p
}

// ─── Code Syntax Highlighting ───────────────────────────────────────────────

function PythonCode({ code }: { code: string }) {
  const highlighted = useMemo(() => {
    return code
      .replace(
        /\b(import|from|as|with|return|if|else|for|in|def|class|and|or|not|True|False|None)\b/g,
        '<span class="text-purple-400">$1</span>'
      )
      .replace(
        /\b(pm|np|az)\b/g,
        '<span class="text-blue-300">$1</span>'
      )
      .replace(
        /\b(Beta|Binomial|Deterministic|Model|sample|summary|plot_posterior)\b/g,
        '<span class="text-yellow-300">$1</span>'
      )
      .replace(
        /(#[^\n]*)/g,
        '<span class="text-gray-500">$1</span>'
      )
      .replace(
        /('(?:[^'\\]|\\.)*')/g,
        '<span class="text-green-400">$1</span>'
      )
      .replace(
        /\b(\d+)\b/g,
        '<span class="text-orange-300">$1</span>'
      );
  }, [code]);

  return (
    <pre className="overflow-x-auto rounded-lg bg-gray-950 p-4 text-sm leading-relaxed">
      <code
        className="font-mono text-gray-200"
        dangerouslySetInnerHTML={{ __html: highlighted }}
      />
    </pre>
  );
}

// ─── Workflow Step Component ────────────────────────────────────────────────

function WorkflowStep({
  number,
  title,
  description,
  active,
}: {
  number: number;
  title: string;
  description: string;
  active?: boolean;
}) {
  return (
    <div
      className={`flex items-start gap-3 rounded-lg border p-3 transition-colors ${
        active
          ? "border-blue-500/50 bg-blue-500/5"
          : "border-border bg-card"
      }`}
    >
      <div
        className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-sm font-bold ${
          active
            ? "bg-blue-500 text-white"
            : "bg-muted text-muted-foreground"
        }`}
      >
        {number}
      </div>
      <div>
        <div className="font-semibold text-sm">{title}</div>
        <div className="text-xs text-muted-foreground mt-0.5">{description}</div>
      </div>
    </div>
  );
}

// ─── Prior Presets ──────────────────────────────────────────────────────────

const PRIOR_PRESETS = {
  uniform: { alpha: 1, beta: 1, label: "Beta(1,1)", desc: "Uniform — no prior knowledge" },
  informative: {
    alpha: 2,
    beta: 5,
    label: "Beta(2,5)",
    desc: "Weakly informative — expect low conversion",
  },
  centered: {
    alpha: 10,
    beta: 10,
    label: "Beta(10,10)",
    desc: "Centered at 50% — strong prior",
  },
} as const;

type PriorKey = keyof typeof PRIOR_PRESETS;

// ─── Constants ──────────────────────────────────────────────────────────────

const N_SAMPLES = 10000;
const HIST_BINS = 80;
const ROPE_LOW = -0.01;
const ROPE_HIGH = 0.01;

// ─── Main Component ────────────────────────────────────────────────────────

export default function Lesson3() {
  const [priorKey, setPriorKey] = useState<PriorKey>("uniform");
  const [visitorsA, setVisitorsA] = useState(1000);
  const [conversionsA, setConversionsA] = useState(120);
  const [visitorsB, setVisitorsB] = useState(1050);
  const [conversionsB, setConversionsB] = useState(145);
  const [activeWorkflowStep, setActiveWorkflowStep] = useState(0);

  const prior = PRIOR_PRESETS[priorKey];

  // Clamp conversions to visitors
  const clampedConvA = Math.min(conversionsA, visitorsA);
  const clampedConvB = Math.min(conversionsB, visitorsB);

  // Prior PDF data
  const priorCurve = useMemo(
    () => betaPdfCurve(prior.alpha, prior.beta),
    [prior.alpha, prior.beta]
  );

  // Posterior parameters (Beta-Binomial conjugacy)
  const postAlphaA = prior.alpha + clampedConvA;
  const postBetaA = prior.beta + visitorsA - clampedConvA;
  const postAlphaB = prior.alpha + clampedConvB;
  const postBetaB = prior.beta + visitorsB - clampedConvB;

  // Sample posteriors
  const samplesA = useMemo(
    () => sampleBeta(postAlphaA, postBetaA, N_SAMPLES, 42),
    [postAlphaA, postBetaA]
  );
  const samplesB = useMemo(
    () => sampleBeta(postAlphaB, postBetaB, N_SAMPLES, 137),
    [postAlphaB, postBetaB]
  );
  const deltasamples = useMemo(
    () => samplesA.map((a, i) => samplesB[i] - a),
    [samplesA, samplesB]
  );

  // P(B > A)
  const pBbetterA = useMemo(() => {
    const count = deltasamples.filter((d) => d > 0).length;
    return (count / deltasamples.length) * 100;
  }, [deltasamples]);

  // In ROPE
  const pInRope = useMemo(() => {
    const count = deltasamples.filter(
      (d) => d >= ROPE_LOW && d <= ROPE_HIGH
    ).length;
    return (count / deltasamples.length) * 100;
  }, [deltasamples]);

  // Posterior chart data — overlapping distributions
  const posteriorChartData = useMemo(() => {
    const minVal = Math.min(...samplesA, ...samplesB);
    const maxVal = Math.max(...samplesA, ...samplesB);
    const margin = (maxVal - minVal) * 0.1;
    const lo = Math.max(0, minVal - margin);
    const hi = Math.min(1, maxVal + margin);

    const histA = buildHistogram(samplesA, HIST_BINS, lo, hi);
    const histB = buildHistogram(samplesB, HIST_BINS, lo, hi);

    return histA.map((a, i) => ({
      x: parseFloat(a.x.toFixed(4)),
      "Page A": parseFloat(a.y.toFixed(2)),
      "Page B": parseFloat(histB[i].y.toFixed(2)),
    }));
  }, [samplesA, samplesB]);

  // Delta chart data
  const deltaChartData = useMemo(() => {
    const minD = Math.min(...deltasamples);
    const maxD = Math.max(...deltasamples);
    const margin = (maxD - minD) * 0.1;
    const lo = minD - margin;
    const hi = maxD + margin;

    const hist = buildHistogram(deltasamples, HIST_BINS, lo, hi);
    return hist.map((d) => ({
      x: parseFloat(d.x.toFixed(4)),
      density: parseFloat(d.y.toFixed(2)),
    }));
  }, [deltasamples]);

  // HDI (94%)
  const hdi = useMemo(() => {
    const sorted = [...deltasamples].sort((a, b) => a - b);
    const credMass = 0.94;
    const nIncluded = Math.floor(credMass * sorted.length);
    let minWidth = Infinity;
    let hdiLow = 0;
    let hdiHigh = 0;
    for (let i = 0; i <= sorted.length - nIncluded; i++) {
      const width = sorted[i + nIncluded - 1] - sorted[i];
      if (width < minWidth) {
        minWidth = width;
        hdiLow = sorted[i];
        hdiHigh = sorted[i + nIncluded - 1];
      }
    }
    return { low: hdiLow, high: hdiHigh };
  }, [deltasamples]);

  // Chi-squared p-value
  const chiPValue = useMemo(
    () => chiSquaredPValue(clampedConvA, visitorsA, clampedConvB, visitorsB),
    [clampedConvA, visitorsA, clampedConvB, visitorsB]
  );

  // Mean delta
  const meanDelta = useMemo(
    () => deltasamples.reduce((s, d) => s + d, 0) / deltasamples.length,
    [deltasamples]
  );

  const rateA = ((clampedConvA / visitorsA) * 100).toFixed(1);
  const rateB = ((clampedConvB / visitorsB) * 100).toFixed(1);

  const handleVisitorsA = useCallback((val: any) => {
    const v = Array.isArray(val) ? val[0] : val;
    setVisitorsA(v);
  }, []);
  const handleConversionsA = useCallback((val: any) => {
    const v = Array.isArray(val) ? val[0] : val;
    setConversionsA(v);
  }, []);
  const handleVisitorsB = useCallback((val: any) => {
    const v = Array.isArray(val) ? val[0] : val;
    setVisitorsB(v);
  }, []);
  const handleConversionsB = useCallback((val: any) => {
    const v = Array.isArray(val) ? val[0] : val;
    setConversionsB(v);
  }, []);

  return (
    <div className="mx-auto max-w-4xl px-4 py-12 sm:px-6 lg:px-8">
      {/* Header */}
      <div className="mb-10">
        <div className="flex items-center gap-3 mb-3">
          <Badge variant="outline">Lesson 3</Badge>
          <Badge variant="secondary">PyMC</Badge>
          <Badge variant="secondary">A/B Testing</Badge>
        </div>
        <h1 className="text-4xl font-bold tracking-tight mb-3">
          Your First PyMC Model: A/B Testing
        </h1>
        <p className="text-lg text-muted-foreground max-w-2xl">
          Build a complete Bayesian A/B test from scratch. Learn the workflow,
          write the model, and interpret results with interactive simulations.
        </p>
      </div>

      {/* ─── Section 1: The Bayesian Workflow ─────────────────────────── */}
      <Card className="mb-8">
        <CardHeader>
          <CardTitle className="text-xl">The Bayesian Workflow</CardTitle>
          <CardDescription>
            Every Bayesian analysis follows these six steps. Click each step to
            highlight it.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {[
              {
                title: "Define the Question",
                desc: 'What do you want to know? "Is Page B better than A?"',
              },
              {
                title: "Choose Priors",
                desc: "What do you believe before seeing data?",
              },
              {
                title: "Define the Likelihood",
                desc: "How does your data relate to the parameters?",
              },
              {
                title: "Observe Data",
                desc: "Feed in the actual observations.",
              },
              {
                title: "Sample the Posterior",
                desc: "Let MCMC explore the parameter space.",
              },
              {
                title: "Check & Interpret",
                desc: "Validate the model, read the results.",
              },
            ].map((step, i) => (
              <div
                key={i}
                onClick={() => setActiveWorkflowStep(i)}
                className="cursor-pointer"
              >
                <WorkflowStep
                  number={i + 1}
                  title={step.title}
                  description={step.desc}
                  active={activeWorkflowStep === i}
                />
              </div>
            ))}
          </div>
          {/* Arrow flow visualization */}
          <div className="mt-4 flex items-center justify-center gap-1 text-muted-foreground text-xs">
            {[1, 2, 3, 4, 5, 6].map((n, i) => (
              <span key={n} className="flex items-center gap-1">
                <span
                  className={`inline-flex h-6 w-6 items-center justify-center rounded-full text-xs font-bold ${
                    activeWorkflowStep === i
                      ? "bg-blue-500 text-white"
                      : "bg-muted"
                  }`}
                >
                  {n}
                </span>
                {i < 5 && <span className="text-muted-foreground">→</span>}
              </span>
            ))}
          </div>
        </CardContent>
      </Card>

      {/* ─── Section 2: A/B Test Scenario ─────────────────────────────── */}
      <Card className="mb-8">
        <CardHeader>
          <CardTitle className="text-xl">The Scenario</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="rounded-lg border border-blue-500/20 bg-blue-500/5 p-5">
            <p className="text-base leading-relaxed mb-4">
              Your website has two landing pages. You ran an experiment:
            </p>
            <div className="grid grid-cols-2 gap-4 mb-4">
              <div className="rounded-lg bg-card border p-4 text-center">
                <div className="text-2xl font-bold text-blue-500">Page A</div>
                <div className="text-sm text-muted-foreground mt-1">
                  120 conversions / 1,000 visitors
                </div>
                <div className="text-lg font-semibold mt-1">12.0%</div>
              </div>
              <div className="rounded-lg bg-card border p-4 text-center">
                <div className="text-2xl font-bold text-emerald-500">Page B</div>
                <div className="text-sm text-muted-foreground mt-1">
                  145 conversions / 1,050 visitors
                </div>
                <div className="text-lg font-semibold mt-1">13.8%</div>
              </div>
            </div>
            <p className="text-base font-semibold text-center">
              Is B really better, or could this be random noise?
            </p>
          </div>
        </CardContent>
      </Card>

      {/* ─── Section 3: Step-by-Step Model Building ───────────────────── */}

      {/* Step 1: Priors */}
      <Card className="mb-8">
        <CardHeader>
          <div className="flex items-center gap-2">
            <Badge>Step 1</Badge>
            <CardTitle className="text-xl">Define Priors</CardTitle>
          </div>
          <CardDescription>
            The prior encodes what you believe about conversion rates before
            seeing data. Try different priors below.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <Tabs
            defaultValue="uniform"
            onValueChange={(val) => setPriorKey(val as PriorKey)}
          >
            <TabsList>
              <TabsTrigger value="uniform">Beta(1,1)</TabsTrigger>
              <TabsTrigger value="informative">Beta(2,5)</TabsTrigger>
              <TabsTrigger value="centered">Beta(10,10)</TabsTrigger>
            </TabsList>

            {(Object.keys(PRIOR_PRESETS) as PriorKey[]).map((key) => {
              const p = PRIOR_PRESETS[key];
              return (
                <TabsContent key={key} value={key}>
                  <div className="mt-4">
                    <div className="mb-2 text-sm text-muted-foreground">
                      <strong>{p.label}</strong> — {p.desc}
                    </div>
                  </div>
                </TabsContent>
              );
            })}
          </Tabs>

          {/* Prior distribution chart */}
          <div className="mt-4 h-52">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={priorCurve}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
                <XAxis
                  dataKey="x"
                  type="number"
                  domain={[0, 1]}
                  tickFormatter={(v: number) => v.toFixed(1)}
                  fontSize={12}
                />
                <YAxis fontSize={12} />
                <Tooltip
                  formatter={(v: any) => v.toFixed(3)}
                  labelFormatter={(l: any) => `p = ${l.toFixed(3)}`}
                />
                <Area
                  type="monotone"
                  dataKey="y"
                  stroke="#6366f1"
                  fill="#6366f1"
                  fillOpacity={0.25}
                  strokeWidth={2}
                  name="Prior density"
                  dot={false}
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-4 rounded-lg bg-amber-500/5 border border-amber-500/20 p-3 text-sm">
            <strong>Why does the prior choice often not matter?</strong> With
            enough data, the likelihood overwhelms the prior. Try switching
            between priors in the interactive simulation below &mdash; with
            1,000+ observations, the posteriors are nearly identical.
          </div>
        </CardContent>
      </Card>

      {/* Step 2: Likelihood */}
      <Card className="mb-8">
        <CardHeader>
          <div className="flex items-center gap-2">
            <Badge>Step 2</Badge>
            <CardTitle className="text-xl">The Likelihood</CardTitle>
          </div>
          <CardDescription>
            The likelihood connects observed data to our parameters.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <p className="text-sm mb-4">
            Each visitor either converts or doesn&apos;t &mdash; a Bernoulli trial. With{" "}
            <InlineMath math="n" /> visitors and conversion rate{" "}
            <InlineMath math="p" />, the number of conversions follows a
            Binomial distribution:
          </p>
          <div className="rounded-lg bg-muted/50 p-4 mb-4 flex justify-center">
            <BlockMath
              math={String.raw`\text{conversions} \sim \text{Binomial}(n, p)`}
            />
          </div>
          <p className="text-sm mb-3">The likelihood function is:</p>
          <div className="rounded-lg bg-muted/50 p-4 mb-4 flex justify-center">
            <BlockMath
              math={String.raw`\mathcal{L}(p \mid k, n) = \binom{n}{k} p^k (1-p)^{n-k}`}
            />
          </div>
          <p className="text-sm text-muted-foreground">
            Combined with our Beta prior, this gives a{" "}
            <strong>conjugate posterior</strong>: if{" "}
            <InlineMath math={String.raw`p \sim \text{Beta}(\alpha, \beta)`} />{" "}
            and we observe <InlineMath math="k" /> successes out of{" "}
            <InlineMath math="n" /> trials, then:
          </p>
          <div className="rounded-lg bg-muted/50 p-4 mt-3 flex justify-center">
            <BlockMath
              math={String.raw`p \mid k, n \sim \text{Beta}(\alpha + k, \;\beta + n - k)`}
            />
          </div>
        </CardContent>
      </Card>

      {/* Step 3: Full PyMC Code */}
      <Card className="mb-8">
        <CardHeader>
          <div className="flex items-center gap-2">
            <Badge>Step 3</Badge>
            <CardTitle className="text-xl">The Complete PyMC Model</CardTitle>
          </div>
          <CardDescription>
            Here&apos;s the full model you would run in Python.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <PythonCode
            code={`import pymc as pm
import numpy as np
import arviz as az

# Data
visitors_a, conversions_a = 1000, 120
visitors_b, conversions_b = 1050, 145

with pm.Model() as ab_model:
    # Priors for conversion rates
    p_a = pm.Beta('p_a', alpha=1, beta=1)
    p_b = pm.Beta('p_b', alpha=1, beta=1)

    # Likelihood
    obs_a = pm.Binomial('obs_a', n=visitors_a, p=p_a, observed=conversions_a)
    obs_b = pm.Binomial('obs_b', n=visitors_b, p=p_b, observed=conversions_b)

    # Derived quantity: is B better?
    delta = pm.Deterministic('delta', p_b - p_a)

    # Sample
    trace = pm.sample(5000, return_inferencedata=True)

# Results
az.summary(trace, var_names=['p_a', 'p_b', 'delta'])
az.plot_posterior(trace, var_names=['delta'], ref_val=0)`}
          />

          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="rounded-lg border p-3">
              <div className="text-xs font-semibold text-muted-foreground uppercase tracking-wider mb-1">
                Key Concept
              </div>
              <div className="text-sm">
                <code className="text-xs bg-muted px-1 py-0.5 rounded font-mono">
                  pm.Deterministic
                </code>{" "}
                tracks derived quantities. Here, <InlineMath math={String.raw`\delta = p_B - p_A`} />{" "}
                lets us directly answer &ldquo;how much better is B?&rdquo;
              </div>
            </div>
            <div className="rounded-lg border p-3">
              <div className="text-xs font-semibold text-muted-foreground uppercase tracking-wider mb-1">
                Why 5,000 Samples?
              </div>
              <div className="text-sm">
                More samples = smoother posterior estimates. PyMC uses NUTS (a
                smart MCMC algorithm) that explores the space efficiently.
              </div>
            </div>
          </div>
        </CardContent>
      </Card>

      <Separator className="my-10" />

      {/* ─── Section 4: Interactive Posterior Simulation ───────────────── */}
      <Card className="mb-8">
        <CardHeader>
          <CardTitle className="text-xl">
            Interactive Posterior Simulation
          </CardTitle>
          <CardDescription>
            Adjust the data and watch the posterior distributions update in real
            time. This uses the exact conjugate posterior (Beta-Binomial) &mdash;
            the same answer PyMC would give.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {/* Sliders */}
          <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 mb-8">
            {/* Page A controls */}
            <div className="space-y-4">
              <div className="text-sm font-semibold text-blue-500 flex items-center gap-2">
                <div className="h-3 w-3 rounded-full bg-blue-500" />
                Page A
              </div>
              <div>
                <div className="flex justify-between text-xs text-muted-foreground mb-2">
                  <span>Visitors</span>
                  <span className="font-mono font-semibold text-foreground">
                    {visitorsA.toLocaleString()}
                  </span>
                </div>
                <Slider
                  value={[visitorsA]}
                  onValueChange={handleVisitorsA}
                  min={100}
                  max={5000}
                  step={10}
                />
              </div>
              <div>
                <div className="flex justify-between text-xs text-muted-foreground mb-2">
                  <span>Conversions</span>
                  <span className="font-mono font-semibold text-foreground">
                    {clampedConvA.toLocaleString()} ({rateA}%)
                  </span>
                </div>
                <Slider
                  value={[clampedConvA]}
                  onValueChange={handleConversionsA}
                  min={1}
                  max={visitorsA}
                  step={1}
                />
              </div>
            </div>
            {/* Page B controls */}
            <div className="space-y-4">
              <div className="text-sm font-semibold text-emerald-500 flex items-center gap-2">
                <div className="h-3 w-3 rounded-full bg-emerald-500" />
                Page B
              </div>
              <div>
                <div className="flex justify-between text-xs text-muted-foreground mb-2">
                  <span>Visitors</span>
                  <span className="font-mono font-semibold text-foreground">
                    {visitorsB.toLocaleString()}
                  </span>
                </div>
                <Slider
                  value={[visitorsB]}
                  onValueChange={handleVisitorsB}
                  min={100}
                  max={5000}
                  step={10}
                />
              </div>
              <div>
                <div className="flex justify-between text-xs text-muted-foreground mb-2">
                  <span>Conversions</span>
                  <span className="font-mono font-semibold text-foreground">
                    {clampedConvB.toLocaleString()} ({rateB}%)
                  </span>
                </div>
                <Slider
                  value={[clampedConvB]}
                  onValueChange={handleConversionsB}
                  min={1}
                  max={visitorsB}
                  step={1}
                />
              </div>
            </div>
          </div>

          {/* Verdict banner */}
          <div
            className={`rounded-xl p-5 mb-6 text-center border ${
              pBbetterA > 95
                ? "bg-emerald-500/10 border-emerald-500/30"
                : pBbetterA > 80
                  ? "bg-amber-500/10 border-amber-500/30"
                  : pBbetterA > 50
                    ? "bg-orange-500/10 border-orange-500/30"
                    : "bg-blue-500/10 border-blue-500/30"
            }`}
          >
            <div className="text-sm text-muted-foreground mb-1">
              Probability that B is better than A
            </div>
            <div className="text-5xl font-bold tracking-tight mb-2">
              {pBbetterA.toFixed(1)}%
            </div>
            <div className="text-base font-semibold">
              {pBbetterA > 95
                ? "Strong evidence: B is better"
                : pBbetterA > 80
                  ? "Moderate evidence: B is likely better"
                  : pBbetterA > 50
                    ? "Weak evidence: B might be better"
                    : "A appears better than B"}
            </div>
            <div className="text-xs text-muted-foreground mt-2">
              Mean <InlineMath math={String.raw`\delta`} /> ={" "}
              {(meanDelta * 100).toFixed(2)} percentage points | 94% HDI: [
              {(hdi.low * 100).toFixed(2)}%, {(hdi.high * 100).toFixed(2)}%]
            </div>
          </div>

          {/* Posterior distributions chart */}
          <div className="mb-2 text-sm font-semibold">
            Posterior Distributions for{" "}
            <InlineMath math="p_A" /> and <InlineMath math="p_B" />
          </div>
          <div className="h-64 mb-8">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={posteriorChartData}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
                <XAxis
                  dataKey="x"
                  type="number"
                  tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`}
                  fontSize={12}
                />
                <YAxis fontSize={12} />
                <Tooltip
                  formatter={(v: any, name: any) => [
                    v.toFixed(2),
                    name,
                  ]}
                  labelFormatter={(l: any) =>
                    `Conversion rate: ${(l * 100).toFixed(2)}%`
                  }
                />
                <Area
                  type="monotone"
                  dataKey="Page A"
                  stroke="#3b82f6"
                  fill="#3b82f6"
                  fillOpacity={0.2}
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
                <Area
                  type="monotone"
                  dataKey="Page B"
                  stroke="#10b981"
                  fill="#10b981"
                  fillOpacity={0.2}
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          {/* Delta distribution chart */}
          <div className="mb-2 text-sm font-semibold">
            Distribution of{" "}
            <InlineMath math={String.raw`\delta = p_B - p_A`} />
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={deltaChartData}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
                <XAxis
                  dataKey="x"
                  type="number"
                  tickFormatter={(v: number) => `${(v * 100).toFixed(1)}%`}
                  fontSize={12}
                />
                <YAxis fontSize={12} />
                <Tooltip
                  formatter={(v: any) => [v.toFixed(2), "Density"]}
                  labelFormatter={(l: any) =>
                    `Delta: ${(l * 100).toFixed(2)}%`
                  }
                />
                <ReferenceLine
                  x={0}
                  stroke="#ef4444"
                  strokeDasharray="4 4"
                  strokeWidth={2}
                  label={{
                    value: "0",
                    position: "top",
                    fill: "#ef4444",
                    fontSize: 12,
                  }}
                />
                <ReferenceArea
                  x1={ROPE_LOW}
                  x2={ROPE_HIGH}
                  fill="#fbbf24"
                  fillOpacity={0.15}
                  label={{
                    value: "ROPE",
                    position: "insideTop",
                    fill: "#fbbf24",
                    fontSize: 11,
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="density"
                  stroke="#8b5cf6"
                  fill="#8b5cf6"
                  fillOpacity={0.25}
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </CardContent>
      </Card>

      {/* ─── Section 5: Interpreting Results ──────────────────────────── */}
      <Card className="mb-8">
        <CardHeader>
          <CardTitle className="text-xl">Interpreting Results</CardTitle>
          <CardDescription>
            Two essential tools for reading Bayesian posteriors.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 gap-6 sm:grid-cols-2">
            {/* HDI */}
            <div className="rounded-lg border p-4">
              <div className="text-sm font-semibold mb-2 flex items-center gap-2">
                <Badge variant="outline">HDI</Badge>
                Highest Density Interval
              </div>
              <p className="text-sm text-muted-foreground mb-3">
                The <strong>94% HDI</strong> is the narrowest interval containing
                94% of the posterior mass. Every point inside the HDI has higher
                probability density than any point outside it.
              </p>
              <div className="rounded bg-muted/50 p-3 font-mono text-sm text-center">
                94% HDI for <InlineMath math={String.raw`\delta`} />:{" "}
                <strong>
                  [{(hdi.low * 100).toFixed(2)}%, {(hdi.high * 100).toFixed(2)}%]
                </strong>
              </div>
              <p className="text-xs text-muted-foreground mt-2">
                If the entire HDI is above 0, you have strong evidence that B is
                better. If it spans 0, the evidence is inconclusive.
              </p>
            </div>

            {/* ROPE */}
            <div className="rounded-lg border p-4">
              <div className="text-sm font-semibold mb-2 flex items-center gap-2">
                <Badge variant="outline">ROPE</Badge>
                Region of Practical Equivalence
              </div>
              <p className="text-sm text-muted-foreground mb-3">
                Even if B is &ldquo;statistically&rdquo; better, a difference of 0.01% is
                meaningless in practice. The ROPE defines a range where the
                difference is too small to care about.
              </p>
              <div className="rounded bg-muted/50 p-3 font-mono text-sm text-center">
                ROPE: [<InlineMath math={String.raw`-1\%`} />,{" "}
                <InlineMath math={String.raw`+1\%`} />] |{" "}
                <strong>{pInRope.toFixed(1)}%</strong> in ROPE
              </div>
              <p className="text-xs text-muted-foreground mt-2">
                If most of the posterior is inside the ROPE, the pages are
                practically equivalent. If it&apos;s outside, the difference matters.
              </p>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* ─── Section 6: Frequentist vs Bayesian ──────────────────────── */}
      <Card className="mb-8">
        <CardHeader>
          <CardTitle className="text-xl">
            Frequentist vs. Bayesian Comparison
          </CardTitle>
          <CardDescription>
            The same data, two fundamentally different interpretations.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 mb-6">
            {/* Frequentist */}
            <div className="rounded-lg border border-orange-500/20 bg-orange-500/5 p-4">
              <div className="text-sm font-bold text-orange-600 dark:text-orange-400 mb-3">
                Frequentist (Chi-squared test)
              </div>
              <div className="text-3xl font-bold font-mono mb-2">
                p = {chiPValue.toFixed(4)}
              </div>
              <div className="text-sm text-muted-foreground mb-3">
                {chiPValue < 0.05
                  ? '"Statistically significant" (p < 0.05)'
                  : '"Not statistically significant" (p >= 0.05)'}
              </div>
              <div className="text-xs text-muted-foreground leading-relaxed">
                The p-value answers:{" "}
                <em>
                  &ldquo;If there were truly no difference, how likely is data
                  this extreme?&rdquo;
                </em>{" "}
                It does <strong>not</strong> tell you the probability that B is
                better.
              </div>
            </div>

            {/* Bayesian */}
            <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/5 p-4">
              <div className="text-sm font-bold text-emerald-600 dark:text-emerald-400 mb-3">
                Bayesian (This lesson)
              </div>
              <div className="text-3xl font-bold font-mono mb-2">
                P(B{">"}A) = {pBbetterA.toFixed(1)}%
              </div>
              <div className="text-sm text-muted-foreground mb-3">
                Direct probability that B&apos;s conversion rate is higher
              </div>
              <div className="text-xs text-muted-foreground leading-relaxed">
                The posterior answers:{" "}
                <em>
                  &ldquo;Given the data we observed, what is the probability
                  that B is better than A?&rdquo;
                </em>{" "}
                This is usually the question you actually want answered.
              </div>
            </div>
          </div>

          <div className="rounded-lg border border-purple-500/20 bg-purple-500/5 p-4">
            <div className="text-sm font-semibold mb-2">The Key Insight</div>
            <div className="text-sm leading-relaxed">
              <strong>Frequentist:</strong> probability of the{" "}
              <em>data</em> given the hypothesis.
              <br />
              <strong>Bayesian:</strong> probability of the{" "}
              <em>hypothesis</em> given the data.
            </div>
            <div className="mt-3 flex justify-center">
              <div className="rounded bg-muted/50 p-3">
                <BlockMath
                  math={String.raw`\underbrace{P(H \mid D)}_{\text{Bayesian}} \neq \underbrace{P(D \mid H)}_{\text{Frequentist}}`}
                />
              </div>
            </div>
            <p className="text-xs text-muted-foreground mt-3 text-center">
              Confusing these two is called the{" "}
              <strong>prosecutor&apos;s fallacy</strong>. &ldquo;p = 0.04&rdquo;
              does not mean &ldquo;4% chance they&apos;re the same.&rdquo;
            </p>
          </div>
        </CardContent>
      </Card>

      {/* ─── Section 7: Key Takeaways ─────────────────────────────────── */}
      <Card className="mb-8">
        <CardHeader>
          <CardTitle className="text-xl">Key Takeaways</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="flex flex-wrap gap-2 mb-6">
            <Badge>Bayesian Workflow</Badge>
            <Badge>Beta-Binomial</Badge>
            <Badge>Conjugate Priors</Badge>
            <Badge>HDI</Badge>
            <Badge>ROPE</Badge>
            <Badge>pm.Deterministic</Badge>
          </div>
          <div className="space-y-3">
            {[
              {
                title: "The Bayesian workflow is systematic",
                desc: "Question → Priors → Likelihood → Data → Sample → Interpret. Follow this for every analysis.",
              },
              {
                title: "Priors matter less than you think",
                desc: "With sufficient data, the likelihood dominates. But priors still provide regularization and encode domain knowledge.",
              },
              {
                title: "Conjugate models give exact answers",
                desc: "Beta + Binomial → Beta posterior. No MCMC needed! But PyMC handles non-conjugate cases where closed forms don't exist.",
              },
              {
                title: "pm.Deterministic tracks derived quantities",
                desc: "Want to know P(B > A)? Define delta = p_b - p_a and read it directly from the posterior.",
              },
              {
                title: "HDI + ROPE = principled decisions",
                desc: "The HDI tells you where the parameter likely is. The ROPE tells you whether the difference matters in practice.",
              },
              {
                title: "Bayesian answers are more intuitive",
                desc: '"93% chance B is better" is clearer than "p = 0.04" for stakeholders and decision-makers.',
              },
            ].map((item, i) => (
              <div key={i} className="flex gap-3 items-start">
                <div className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-primary text-primary-foreground text-xs font-bold mt-0.5">
                  {i + 1}
                </div>
                <div>
                  <div className="text-sm font-semibold">{item.title}</div>
                  <div className="text-sm text-muted-foreground">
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
          href="/lessons/2-distributions"
          className="text-muted-foreground hover:text-foreground transition-colors"
        >
          &larr; Lesson 2: Distributions
        </a>
        <a
          href="/lessons/4-mcmc"
          className="text-muted-foreground hover:text-foreground transition-colors"
        >
          Lesson 4: MCMC Sampling &rarr;
        </a>
      </div>
    </div>
  );
}
