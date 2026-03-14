"use client";

import { useState, useMemo } from "react";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { Slider } from "@/components/ui/slider";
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
  ReferenceLine,
} from "recharts";
import "katex/dist/katex.min.css";
import { InlineMath, BlockMath } from "react-katex";

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------

function logGamma(z: number): number {
  // Lanczos approximation
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  z -= 1;
  const g = 7;
  const c = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028,
    771.32342877765313, -176.61502916214059, 12.507343278686905,
    -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  let x = c[0];
  for (let i = 1; i < g + 2; i++) {
    x += c[i] / (z + i);
  }
  const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

function gamma(z: number): number {
  return Math.exp(logGamma(z));
}

function betaFunction(a: number, b: number): number {
  return Math.exp(logGamma(a) + logGamma(b) - logGamma(a + b));
}

function betaPdf(x: number, alpha: number, beta: number): number {
  if (x <= 0 || x >= 1) return 0;
  return (
    Math.pow(x, alpha - 1) *
    Math.pow(1 - x, beta - 1) /
    betaFunction(alpha, beta)
  );
}

function normalPdf(x: number, mu: number, sigma: number): number {
  const coeff = 1 / (sigma * Math.sqrt(2 * Math.PI));
  const exponent = -0.5 * Math.pow((x - mu) / sigma, 2);
  return coeff * Math.exp(exponent);
}

function halfNormalPdf(x: number, sigma: number): number {
  if (x < 0) return 0;
  return 2 * normalPdf(x, 0, sigma);
}

function binomialCoeff(n: number, k: number): number {
  return Math.exp(logGamma(n + 1) - logGamma(k + 1) - logGamma(n - k + 1));
}

function binomialPmf(k: number, n: number, p: number): number {
  if (k < 0 || k > n) return 0;
  return binomialCoeff(n, k) * Math.pow(p, k) * Math.pow(1 - p, n - k);
}

// ---------------------------------------------------------------------------
// Reusable slider label component
// ---------------------------------------------------------------------------

function ParamSlider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  displayValue,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  displayValue?: string;
}) {
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center justify-between text-sm">
        <span className="font-medium text-foreground/80">
          <InlineMath math={label} />
        </span>
        <span className="font-mono text-xs text-muted-foreground">
          {displayValue ?? value.toFixed(2)}
        </span>
      </div>
      <Slider
        min={min}
        max={max}
        step={step}
        value={[value]}
        onValueChange={(v: any) => onChange(v[0])}
      />
    </div>
  );
}

// ---------------------------------------------------------------------------
// CodeBlock
// ---------------------------------------------------------------------------

function CodeBlock({ code }: { code: string }) {
  return (
    <pre className="overflow-x-auto rounded-lg bg-zinc-900 p-4 text-sm leading-relaxed text-zinc-100 dark:bg-zinc-950">
      <code>{code}</code>
    </pre>
  );
}

// ---------------------------------------------------------------------------
// Section components
// ---------------------------------------------------------------------------

function WhyDistributionsMatter() {
  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-xl">Why Distributions Matter</CardTitle>
        <CardDescription>
          The language of uncertainty
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <p className="leading-relaxed text-foreground/80">
          In Bayesian statistics, <strong>every parameter is a distribution</strong>, not a
          single number. Distributions encode what we believe about a quantity{" "}
          <em>and how uncertain we are</em> about it.
        </p>
        <div className="rounded-lg border border-border bg-muted/30 p-4 space-y-2">
          <p className="text-sm leading-relaxed text-foreground/70">
            A frequentist says: &quot;The coin has a true probability{" "}
            <InlineMath math="p = 0.5" />.&quot;
          </p>
          <p className="text-sm leading-relaxed text-foreground/70">
            A Bayesian says: &quot;My <strong>belief</strong> about{" "}
            <InlineMath math="p" /> is described by a distribution &mdash; maybe a{" "}
            <InlineMath math="\text{Beta}(10, 10)" /> centered at 0.5 with some
            spread reflecting my uncertainty.&quot;
          </p>
        </div>
        <p className="leading-relaxed text-foreground/80">
          When we build a model in PyMC, we choose distributions for three roles:
        </p>
        <ul className="ml-4 list-disc space-y-1 text-foreground/80">
          <li>
            <strong>Priors</strong> &mdash; our beliefs <em>before</em> seeing data
          </li>
          <li>
            <strong>Likelihoods</strong> &mdash; how data is generated given
            parameters
          </li>
          <li>
            <strong>Posteriors</strong> &mdash; updated beliefs <em>after</em>{" "}
            seeing data
          </li>
        </ul>
        <p className="leading-relaxed text-foreground/80">
          This lesson introduces the most common distributions you will use
          as building blocks.
        </p>
      </CardContent>
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Bernoulli
// ---------------------------------------------------------------------------

function BernoulliDistribution() {
  const [p, setP] = useState(0.5);

  const data = [
    { x: "0 (Tails)", probability: +(1 - p).toFixed(4) },
    { x: "1 (Heads)", probability: +p.toFixed(4) },
  ];

  return (
    <Card>
      <CardHeader>
        <CardTitle>Bernoulli Distribution</CardTitle>
        <CardDescription>A single coin flip</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <p className="text-sm leading-relaxed text-foreground/80">
          The simplest discrete distribution: a single trial with two outcomes.
          Parameterized by{" "}
          <InlineMath math="p" />, the probability of success.
        </p>
        <BlockMath math="P(X = k) = p^k (1-p)^{1-k}, \quad k \in \{0, 1\}" />

        <ParamSlider
          label="p"
          value={p}
          min={0}
          max={1}
          step={0.01}
          onChange={setP}
        />

        <div className="h-56">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data} barCategoryGap="30%">
              <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
              <XAxis dataKey="x" tick={{ fontSize: 12 }} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 12 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "hsl(var(--card))",
                  border: "1px solid hsl(var(--border))",
                  borderRadius: "0.5rem",
                  fontSize: "0.75rem",
                }}
              />
              <Bar dataKey="probability" fill="hsl(var(--primary))" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="rounded-lg border border-border bg-muted/30 p-3 text-xs text-foreground/60">
          <strong>PyMC:</strong>{" "}
          <code>pm.Bernoulli(&apos;flip&apos;, p={p.toFixed(2)})</code>
        </div>
      </CardContent>
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Binomial
// ---------------------------------------------------------------------------

function BinomialDistribution() {
  const [n, setN] = useState(10);
  const [p, setP] = useState(0.5);

  const data = useMemo(() => {
    return Array.from({ length: n + 1 }, (_, k) => ({
      k,
      probability: +binomialPmf(k, n, p).toFixed(6),
    }));
  }, [n, p]);

  return (
    <Card>
      <CardHeader>
        <CardTitle>Binomial Distribution</CardTitle>
        <CardDescription>Multiple coin flips</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <p className="text-sm leading-relaxed text-foreground/80">
          The number of successes in <InlineMath math="n" /> independent
          Bernoulli trials, each with success probability{" "}
          <InlineMath math="p" />.
        </p>
        <BlockMath math="P(X = k) = \binom{n}{k} p^k (1-p)^{n-k}" />

        <div className="grid gap-4 sm:grid-cols-2">
          <ParamSlider
            label="n"
            value={n}
            min={1}
            max={50}
            step={1}
            onChange={setN}
            displayValue={n.toString()}
          />
          <ParamSlider
            label="p"
            value={p}
            min={0}
            max={1}
            step={0.01}
            onChange={setP}
          />
        </div>

        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data}>
              <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
              <XAxis dataKey="k" tick={{ fontSize: 10 }} />
              <YAxis tick={{ fontSize: 10 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "hsl(var(--card))",
                  border: "1px solid hsl(var(--border))",
                  borderRadius: "0.5rem",
                  fontSize: "0.75rem",
                }}
              />
              <Bar dataKey="probability" fill="hsl(var(--primary))" radius={[2, 2, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="text-xs text-foreground/60">
          <InlineMath math={`\\text{Mean} = np = ${(n * p).toFixed(2)}`} />{" "}
          &nbsp;&middot;&nbsp;{" "}
          <InlineMath
            math={`\\text{Var} = np(1-p) = ${(n * p * (1 - p)).toFixed(2)}`}
          />
        </div>
      </CardContent>
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Beta
// ---------------------------------------------------------------------------

function BetaDistribution() {
  const [alpha, setAlpha] = useState(2);
  const [beta, setBeta] = useState(5);

  const data = useMemo(() => {
    const points: { x: number; pdf: number }[] = [];
    const steps = 200;
    for (let i = 1; i < steps; i++) {
      const x = i / steps;
      points.push({ x: +x.toFixed(4), pdf: +betaPdf(x, alpha, beta).toFixed(6) });
    }
    return points;
  }, [alpha, beta]);

  const mean = alpha / (alpha + beta);

  return (
    <Card>
      <CardHeader>
        <CardTitle>Beta Distribution</CardTitle>
        <CardDescription>The &quot;distribution of probabilities&quot;</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <p className="text-sm leading-relaxed text-foreground/80">
          Defined on <InlineMath math="[0, 1]" />, the Beta distribution is
          ideal for modeling probabilities. It is parameterized by{" "}
          <InlineMath math="\alpha" /> and <InlineMath math="\beta" />.
        </p>
        <BlockMath math="f(x; \alpha, \beta) = \frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha, \beta)}" />

        <div className="grid gap-4 sm:grid-cols-2">
          <ParamSlider
            label="\alpha"
            value={alpha}
            min={0.1}
            max={20}
            step={0.1}
            onChange={setAlpha}
          />
          <ParamSlider
            label="\beta"
            value={beta}
            min={0.1}
            max={20}
            step={0.1}
            onChange={setBeta}
          />
        </div>

        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={data}>
              <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
              <XAxis
                dataKey="x"
                type="number"
                domain={[0, 1]}
                tickCount={6}
                tick={{ fontSize: 10 }}
              />
              <YAxis tick={{ fontSize: 10 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "hsl(var(--card))",
                  border: "1px solid hsl(var(--border))",
                  borderRadius: "0.5rem",
                  fontSize: "0.75rem",
                }}
                formatter={(value) => typeof value === "number" ? value.toFixed(4) : value}
              />
              <Area
                type="monotone"
                dataKey="pdf"
                stroke="hsl(var(--primary))"
                fill="hsl(var(--primary))"
                fillOpacity={0.2}
                strokeWidth={2}
                dot={false}
                isAnimationActive={false}
              />
              <ReferenceLine
                x={mean}
                stroke="hsl(var(--primary))"
                strokeDasharray="4 4"
                strokeOpacity={0.6}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        <div className="text-xs text-foreground/60">
          <InlineMath math={`\\text{Mean} = \\frac{\\alpha}{\\alpha+\\beta} = ${mean.toFixed(3)}`} />
        </div>

        <Separator />

        <div className="space-y-2">
          <p className="text-sm font-medium text-foreground/80">
            Common parameterizations:
          </p>
          <div className="grid gap-2 sm:grid-cols-2">
            {[
              {
                params: "Beta(1, 1)",
                desc: "Uniform — no prior knowledge",
                a: 1,
                b: 1,
              },
              {
                params: "Beta(2, 2)",
                desc: "Gentle peak at 0.5",
                a: 2,
                b: 2,
              },
              {
                params: "Beta(10, 10)",
                desc: "Strong belief in 0.5",
                a: 10,
                b: 10,
              },
              {
                params: "Beta(1, 5)",
                desc: "Skewed toward 0",
                a: 1,
                b: 5,
              },
            ].map(({ params, desc, a, b }) => (
              <button
                key={params}
                type="button"
                onClick={() => {
                  setAlpha(a);
                  setBeta(b);
                }}
                className="flex flex-col rounded-lg border border-border bg-muted/20 p-2.5 text-left transition-colors hover:bg-muted/50"
              >
                <span className="text-xs font-semibold text-foreground">
                  {params}
                </span>
                <span className="text-xs text-muted-foreground">{desc}</span>
              </button>
            ))}
          </div>
        </div>
      </CardContent>
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Normal
// ---------------------------------------------------------------------------

function NormalDistribution() {
  const [mu, setMu] = useState(0);
  const [sigma, setSigma] = useState(1);

  const data = useMemo(() => {
    const points: { x: number; pdf: number; within1: number; within2: number; within3: number }[] = [];
    const lo = mu - 4 * sigma;
    const hi = mu + 4 * sigma;
    const steps = 200;
    for (let i = 0; i <= steps; i++) {
      const x = lo + (i / steps) * (hi - lo);
      const pdf = normalPdf(x, mu, sigma);
      const dist = Math.abs(x - mu);
      points.push({
        x: +x.toFixed(4),
        pdf: +pdf.toFixed(6),
        within1: dist <= sigma ? +pdf.toFixed(6) : 0,
        within2: dist <= 2 * sigma ? +pdf.toFixed(6) : 0,
        within3: dist <= 3 * sigma ? +pdf.toFixed(6) : 0,
      });
    }
    return points;
  }, [mu, sigma]);

  return (
    <Card>
      <CardHeader>
        <CardTitle>Normal (Gaussian) Distribution</CardTitle>
        <CardDescription>The bell curve</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <p className="text-sm leading-relaxed text-foreground/80">
          The most common continuous distribution. Parameterized by mean{" "}
          <InlineMath math="\mu" /> and standard deviation{" "}
          <InlineMath math="\sigma" />.
        </p>
        <BlockMath math="f(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)" />

        <div className="grid gap-4 sm:grid-cols-2">
          <ParamSlider
            label="\mu"
            value={mu}
            min={-5}
            max={5}
            step={0.1}
            onChange={setMu}
          />
          <ParamSlider
            label="\sigma"
            value={sigma}
            min={0.1}
            max={5}
            step={0.1}
            onChange={setSigma}
          />
        </div>

        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={data}>
              <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
              <XAxis
                dataKey="x"
                type="number"
                tickCount={7}
                tick={{ fontSize: 10 }}
              />
              <YAxis tick={{ fontSize: 10 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "hsl(var(--card))",
                  border: "1px solid hsl(var(--border))",
                  borderRadius: "0.5rem",
                  fontSize: "0.75rem",
                }}
                formatter={(value) => typeof value === "number" ? value.toFixed(4) : value}
              />
              <Area
                type="monotone"
                dataKey="within3"
                stroke="none"
                fill="hsl(var(--primary))"
                fillOpacity={0.08}
                dot={false}
                isAnimationActive={false}
              />
              <Area
                type="monotone"
                dataKey="within2"
                stroke="none"
                fill="hsl(var(--primary))"
                fillOpacity={0.12}
                dot={false}
                isAnimationActive={false}
              />
              <Area
                type="monotone"
                dataKey="within1"
                stroke="none"
                fill="hsl(var(--primary))"
                fillOpacity={0.2}
                dot={false}
                isAnimationActive={false}
              />
              <Area
                type="monotone"
                dataKey="pdf"
                stroke="hsl(var(--primary))"
                fill="none"
                strokeWidth={2}
                dot={false}
                isAnimationActive={false}
              />
              <ReferenceLine
                x={mu}
                stroke="hsl(var(--primary))"
                strokeDasharray="4 4"
                strokeOpacity={0.5}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        <div className="rounded-lg border border-border bg-muted/30 p-3 space-y-1">
          <p className="text-xs font-medium text-foreground/70">
            The 68-95-99.7 Rule:
          </p>
          <ul className="ml-3 list-disc text-xs text-foreground/60 space-y-0.5">
            <li>
              <strong>68%</strong> of values fall within{" "}
              <InlineMath math="\mu \pm 1\sigma" /> (darkest shading)
            </li>
            <li>
              <strong>95%</strong> of values fall within{" "}
              <InlineMath math="\mu \pm 2\sigma" /> (medium shading)
            </li>
            <li>
              <strong>99.7%</strong> of values fall within{" "}
              <InlineMath math="\mu \pm 3\sigma" /> (lightest shading)
            </li>
          </ul>
        </div>
      </CardContent>
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Half-Normal
// ---------------------------------------------------------------------------

function HalfNormalDistribution() {
  const [sigma, setSigma] = useState(1);

  const data = useMemo(() => {
    const points: { x: number; pdf: number }[] = [];
    const hi = 4 * sigma;
    const steps = 200;
    for (let i = 0; i <= steps; i++) {
      const x = (i / steps) * hi;
      points.push({
        x: +x.toFixed(4),
        pdf: +halfNormalPdf(x, sigma).toFixed(6),
      });
    }
    return points;
  }, [sigma]);

  return (
    <Card>
      <CardHeader>
        <CardTitle>Half-Normal Distribution</CardTitle>
        <CardDescription>
          For positive-only parameters like standard deviations
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <p className="text-sm leading-relaxed text-foreground/80">
          The Half-Normal is a Normal distribution folded at zero. It is defined
          only for <InlineMath math="x \geq 0" /> and commonly used as a prior
          for scale parameters (e.g., standard deviations) that must be positive.
        </p>
        <BlockMath math="f(x; \sigma) = \frac{2}{\sigma\sqrt{2\pi}} \exp\!\left(-\frac{x^2}{2\sigma^2}\right), \quad x \geq 0" />

        <ParamSlider
          label="\sigma"
          value={sigma}
          min={0.1}
          max={5}
          step={0.1}
          onChange={setSigma}
        />

        <div className="h-56">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={data}>
              <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
              <XAxis
                dataKey="x"
                type="number"
                tickCount={6}
                tick={{ fontSize: 10 }}
              />
              <YAxis tick={{ fontSize: 10 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "hsl(var(--card))",
                  border: "1px solid hsl(var(--border))",
                  borderRadius: "0.5rem",
                  fontSize: "0.75rem",
                }}
                formatter={(value) => typeof value === "number" ? value.toFixed(4) : value}
              />
              <Area
                type="monotone"
                dataKey="pdf"
                stroke="hsl(var(--primary))"
                fill="hsl(var(--primary))"
                fillOpacity={0.2}
                strokeWidth={2}
                dot={false}
                isAnimationActive={false}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        <div className="rounded-lg border border-border bg-muted/30 p-3 text-xs text-foreground/60">
          <strong>PyMC:</strong>{" "}
          <code>pm.HalfNormal(&apos;sigma&apos;, sigma={sigma.toFixed(1)})</code>
        </div>
      </CardContent>
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Conjugate Priors
// ---------------------------------------------------------------------------

function ConjugatePriors() {
  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-xl">Conjugate Priors</CardTitle>
        <CardDescription>
          When the posterior has the same form as the prior
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <p className="text-sm leading-relaxed text-foreground/80">
          A prior is <strong>conjugate</strong> to a likelihood when the resulting
          posterior belongs to the same distribution family as the prior. This is
          important because it gives us a closed-form update rule &mdash; no
          complex sampling needed.
        </p>

        <div className="space-y-3">
          <div className="rounded-lg border border-border bg-muted/20 p-4 space-y-2">
            <p className="text-sm font-medium text-foreground">
              Beta &rarr; Binomial
            </p>
            <p className="text-xs text-foreground/60">
              If the prior on <InlineMath math="p" /> is{" "}
              <InlineMath math="\text{Beta}(\alpha, \beta)" /> and we observe{" "}
              <InlineMath math="k" /> successes in <InlineMath math="n" />{" "}
              trials, the posterior is:
            </p>
            <BlockMath math="p \mid \text{data} \sim \text{Beta}(\alpha + k,\; \beta + n - k)" />
            <p className="text-xs text-foreground/60">
              We simply add observed successes to{" "}
              <InlineMath math="\alpha" /> and failures to{" "}
              <InlineMath math="\beta" />. The prior &quot;pseudo-counts&quot;
              blend smoothly with real data.
            </p>
          </div>

          <div className="rounded-lg border border-border bg-muted/20 p-4 space-y-2">
            <p className="text-sm font-medium text-foreground">
              Normal &rarr; Normal
            </p>
            <p className="text-xs text-foreground/60">
              If the prior on <InlineMath math="\mu" /> is{" "}
              <InlineMath math="\text{Normal}(\mu_0, \sigma_0)" /> and we observe
              data from <InlineMath math="\text{Normal}(\mu, \sigma)" />, the
              posterior for <InlineMath math="\mu" /> is also Normal. The
              posterior mean is a precision-weighted average of the prior mean
              and the data mean.
            </p>
          </div>
        </div>

        <div className="rounded-lg border border-border bg-muted/30 p-3 text-xs text-foreground/60">
          <strong>Why it matters:</strong> Modern tools like PyMC use MCMC
          sampling that works for <em>any</em> prior-likelihood combination. But
          understanding conjugacy gives you intuition for how priors and data
          interact, and conjugate models can serve as fast analytical benchmarks.
        </div>
      </CardContent>
    </Card>
  );
}

// ---------------------------------------------------------------------------
// PyMC Distribution Zoo
// ---------------------------------------------------------------------------

function DistributionZoo() {
  const code = `import pymc as pm

with pm.Model() as model:
    # Continuous priors
    mu = pm.Normal('mu', mu=0, sigma=1)
    sigma = pm.HalfNormal('sigma', sigma=1)

    # Discrete
    p = pm.Beta('p', alpha=2, beta=5)
    count = pm.Binomial('count', n=10, p=p)

    # Common choices
    tau = pm.Exponential('tau', lam=1)        # Rate parameters
    category = pm.Categorical('cat', p=[0.3, 0.5, 0.2])`;

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-xl">
          PyMC Distribution Zoo
        </CardTitle>
        <CardDescription>
          Putting it all together in code
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <p className="text-sm leading-relaxed text-foreground/80">
          PyMC provides a rich library of distributions. Here is a model that
          showcases the ones we covered (and a couple more):
        </p>

        <CodeBlock code={code} />

        <div className="grid gap-2 sm:grid-cols-2 text-xs text-foreground/60">
          <div className="rounded-lg border border-border p-2.5 space-y-1">
            <p className="font-medium text-foreground/80">Continuous</p>
            <ul className="ml-3 list-disc space-y-0.5">
              <li><code>pm.Normal</code> &mdash; bell curve</li>
              <li><code>pm.HalfNormal</code> &mdash; positive scale</li>
              <li><code>pm.Beta</code> &mdash; probabilities</li>
              <li><code>pm.Exponential</code> &mdash; rates, wait times</li>
              <li><code>pm.Uniform</code> &mdash; bounded flat prior</li>
            </ul>
          </div>
          <div className="rounded-lg border border-border p-2.5 space-y-1">
            <p className="font-medium text-foreground/80">Discrete</p>
            <ul className="ml-3 list-disc space-y-0.5">
              <li><code>pm.Bernoulli</code> &mdash; single trial</li>
              <li><code>pm.Binomial</code> &mdash; count of successes</li>
              <li><code>pm.Poisson</code> &mdash; event counts</li>
              <li><code>pm.Categorical</code> &mdash; multi-class</li>
            </ul>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Key Takeaways
// ---------------------------------------------------------------------------

function KeyTakeaways() {
  const takeaways = [
    "Every parameter is a distribution, not a point estimate",
    "Beta is the go-to prior for probabilities (values in [0,1])",
    "Normal is versatile for unbounded real-valued parameters",
    "HalfNormal constrains parameters to be positive",
    "Conjugate priors yield analytically tractable posteriors",
    "Start with weakly informative priors and let the data speak",
  ];

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-xl">Key Takeaways</CardTitle>
      </CardHeader>
      <CardContent>
        <div className="flex flex-wrap gap-2">
          {takeaways.map((t) => (
            <Badge key={t} variant="secondary" className="text-xs">
              {t}
            </Badge>
          ))}
        </div>
      </CardContent>
    </Card>
  );
}

// ===========================================================================
// Main Page
// ===========================================================================

export default function DistributionsLesson() {
  return (
    <div className="min-h-screen bg-zinc-50 font-sans dark:bg-black">
      <main className="mx-auto max-w-3xl space-y-8 px-4 py-16 sm:px-6">
        {/* Header */}
        <div className="space-y-2">
          <Badge variant="outline" className="text-xs">
            Lesson 2
          </Badge>
          <h1 className="text-3xl font-bold tracking-tight text-foreground">
            Probability Distributions
          </h1>
          <p className="text-base text-muted-foreground">
            The building blocks of every Bayesian model.
          </p>
        </div>

        <Separator />

        {/* Section 1 */}
        <WhyDistributionsMatter />

        <Separator />

        {/* Section 2 — Discrete */}
        <div className="space-y-4">
          <h2 className="text-xl font-semibold tracking-tight text-foreground">
            Discrete Distributions
          </h2>
          <p className="text-sm text-muted-foreground">
            Distributions over countable outcomes &mdash; coin flips, counts,
            categories.
          </p>

          <Tabs defaultValue="bernoulli">
            <TabsList>
              <TabsTrigger value="bernoulli">Bernoulli</TabsTrigger>
              <TabsTrigger value="binomial">Binomial</TabsTrigger>
            </TabsList>
            <TabsContent value="bernoulli" className="mt-4">
              <BernoulliDistribution />
            </TabsContent>
            <TabsContent value="binomial" className="mt-4">
              <BinomialDistribution />
            </TabsContent>
          </Tabs>
        </div>

        <Separator />

        {/* Section 3 — Continuous */}
        <div className="space-y-4">
          <h2 className="text-xl font-semibold tracking-tight text-foreground">
            Continuous Distributions
          </h2>
          <p className="text-sm text-muted-foreground">
            Distributions over the real line (or subsets of it).
          </p>

          <Tabs defaultValue="beta">
            <TabsList>
              <TabsTrigger value="beta">Beta</TabsTrigger>
              <TabsTrigger value="normal">Normal</TabsTrigger>
              <TabsTrigger value="halfnormal">Half-Normal</TabsTrigger>
            </TabsList>
            <TabsContent value="beta" className="mt-4">
              <BetaDistribution />
            </TabsContent>
            <TabsContent value="normal" className="mt-4">
              <NormalDistribution />
            </TabsContent>
            <TabsContent value="halfnormal" className="mt-4">
              <HalfNormalDistribution />
            </TabsContent>
          </Tabs>
        </div>

        <Separator />

        {/* Section 4 — Conjugate Priors */}
        <ConjugatePriors />

        <Separator />

        {/* Section 5 — PyMC Zoo */}
        <DistributionZoo />

        <Separator />

        {/* Section 6 — Takeaways */}
        <KeyTakeaways />

        <div className="pt-8 text-center text-xs text-muted-foreground">
          Next up: Lesson 3 &mdash; Building Your First PyMC Model
        </div>
      </main>
    </div>
  );
}
