"use client";

import { useState, useMemo, useCallback } from "react";
import {
  Card,
  CardHeader,
  CardTitle,
  CardDescription,
  CardContent,
} from "@/components/ui/card";
import { Slider } from "@/components/ui/slider";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { Button } from "@/components/ui/button";
import "katex/dist/katex.min.css";
import { InlineMath, BlockMath } from "react-katex";
import {
  BarChart,
  Bar,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts";

// ---------- Math helpers ----------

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

function generateBetaData(
  alpha: number,
  beta: number,
  points: number = 200
): { x: number; pdf: number }[] {
  const data: { x: number; pdf: number }[] = [];
  for (let i = 1; i < points; i++) {
    const x = i / points;
    data.push({ x: parseFloat(x.toFixed(4)), pdf: betaPdf(x, alpha, beta) });
  }
  return data;
}

// ---------- Section Components ----------

function SectionNumber({ n }: { n: number }) {
  return (
    <span className="mr-3 inline-flex size-8 items-center justify-center rounded-full bg-primary text-sm font-bold text-primary-foreground">
      {n}
    </span>
  );
}

// ---------- Main Page ----------

export default function BayesTheoremLesson() {
  // Medical test state
  const [prevalence, setPrevalence] = useState(0.01);
  const [sensitivity, setSensitivity] = useState(0.95);
  const [specificity, setSpecificity] = useState(0.95);

  // Beta distribution state
  const [alpha, setAlpha] = useState(1);
  const [beta, setBeta] = useState(1);

  // Derived: Bayes calculation for medical test
  const medicalCalc = useMemo(() => {
    const prev = prevalence;
    const sens = sensitivity;
    const spec = specificity;

    const pPositive = sens * prev + (1 - spec) * (1 - prev);
    const pDiseaseGivenPositive = pPositive > 0 ? (sens * prev) / pPositive : 0;
    const pNoDiseaseGivenPositive = 1 - pDiseaseGivenPositive;

    return {
      prior: prev,
      sensitivity: sens,
      specificity: spec,
      pPositive,
      pDiseaseGivenPositive,
      pNoDiseaseGivenPositive,
    };
  }, [prevalence, sensitivity, specificity]);

  const medicalChartData = useMemo(
    () => [
      {
        name: "Has Disease",
        probability: parseFloat(
          (medicalCalc.pDiseaseGivenPositive * 100).toFixed(2)
        ),
      },
      {
        name: "No Disease",
        probability: parseFloat(
          (medicalCalc.pNoDiseaseGivenPositive * 100).toFixed(2)
        ),
      },
    ],
    [medicalCalc]
  );

  // Beta distribution data
  const betaData = useMemo(() => generateBetaData(alpha, beta), [alpha, beta]);

  const observeHeads = useCallback(() => setAlpha((a) => a + 1), []);
  const observeTails = useCallback(() => setBeta((b) => b + 1), []);
  const resetBeta = useCallback(() => {
    setAlpha(1);
    setBeta(1);
  }, []);

  const betaMean = alpha / (alpha + beta);

  return (
    <div className="min-h-screen bg-background">
      <div className="mx-auto max-w-4xl px-4 py-12 sm:px-6 lg:px-8">
        {/* Header */}
        <header className="mb-12 text-center">
          <Badge variant="secondary" className="mb-4">
            Lesson 1
          </Badge>
          <h1 className="mb-3 text-4xl font-bold tracking-tight text-foreground sm:text-5xl">
            Bayes&apos; Theorem
          </h1>
          <p className="mx-auto max-w-2xl text-lg text-muted-foreground">
            The foundation of Bayesian statistics: how to update your beliefs
            when new evidence arrives.
          </p>
        </header>

        <div className="space-y-8">
          {/* ===== Section 1: What is Bayesian Thinking? ===== */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center text-xl">
                <SectionNumber n={1} />
                What is Bayesian Thinking?
              </CardTitle>
              <CardDescription>
                Reasoning under uncertainty by updating beliefs with evidence
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4 leading-relaxed text-foreground/90">
              <p>
                Imagine you wake up with a headache. Before checking anything,
                you might think: <em>&quot;Probably just dehydration or
                stress.&quot;</em> That is your{" "}
                <strong className="text-primary">prior belief</strong>.
              </p>
              <p>
                Then you take your temperature and discover you have a fever.
                This is new <strong className="text-primary">evidence</strong>.
                Now you update: <em>&quot;Maybe I&apos;m getting sick.&quot;</em>{" "}
                Your revised belief is the{" "}
                <strong className="text-primary">posterior</strong>.
              </p>
              <p>
                Bayesian thinking formalises this intuitive process. Instead of
                asking <em>&quot;Is it true or false?&quot;</em>, we ask{" "}
                <em>
                  &quot;How much should I update my confidence given the new
                  data?&quot;
                </em>
              </p>

              <div className="mt-4 rounded-lg border border-primary/20 bg-primary/5 p-4">
                <p className="text-sm font-medium text-primary">
                  The Bayesian recipe
                </p>
                <ol className="mt-2 list-inside list-decimal space-y-1 text-sm text-foreground/80">
                  <li>Start with a prior belief about the world.</li>
                  <li>Observe new data (evidence).</li>
                  <li>
                    Use Bayes&apos; Theorem to compute the posterior belief.
                  </li>
                  <li>The posterior becomes your new prior as more data arrives.</li>
                </ol>
              </div>
            </CardContent>
          </Card>

          {/* ===== Section 2: The Formula ===== */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center text-xl">
                <SectionNumber n={2} />
                Bayes&apos; Theorem
              </CardTitle>
              <CardDescription>
                The mathematical engine behind belief updating
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              <div className="flex justify-center rounded-lg border bg-muted/30 py-6">
                <BlockMath
                  math={
                    "P(H \\mid D) = \\frac{P(D \\mid H) \\; P(H)}{P(D)}"
                  }
                />
              </div>

              <div className="grid gap-4 sm:grid-cols-2">
                {[
                  {
                    term: "P(H)",
                    label: "Prior",
                    desc: "Your initial belief about hypothesis H before seeing data.",
                    color: "bg-blue-500/10 text-blue-600 dark:text-blue-400",
                  },
                  {
                    term: "P(D \\mid H)",
                    label: "Likelihood",
                    desc: "How probable the observed data is if H is true.",
                    color:
                      "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400",
                  },
                  {
                    term: "P(D)",
                    label: "Evidence",
                    desc: "Total probability of observing the data under all hypotheses.",
                    color:
                      "bg-amber-500/10 text-amber-600 dark:text-amber-400",
                  },
                  {
                    term: "P(H \\mid D)",
                    label: "Posterior",
                    desc: "Your updated belief after accounting for the data.",
                    color:
                      "bg-purple-500/10 text-purple-600 dark:text-purple-400",
                  },
                ].map(({ term, label, desc, color }) => (
                  <div
                    key={label}
                    className={`rounded-lg p-4 ${color.split(" ")[0]}`}
                  >
                    <div className="mb-1 flex items-center gap-2">
                      <InlineMath math={term} />
                      <span
                        className={`text-sm font-semibold ${color
                          .split(" ")
                          .slice(1)
                          .join(" ")}`}
                      >
                        &mdash; {label}
                      </span>
                    </div>
                    <p className="text-sm text-foreground/70">{desc}</p>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>

          {/* ===== Section 3: Interactive Medical Test ===== */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center text-xl">
                <SectionNumber n={3} />
                Interactive: Medical Test
              </CardTitle>
              <CardDescription>
                Drag the sliders to see how prevalence, sensitivity, and
                specificity affect the probability of actually having a disease
                after testing positive.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              {/* Sliders */}
              <div className="space-y-5">
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-sm">
                    <span className="font-medium">
                      Disease prevalence (prior)
                    </span>
                    <span className="font-mono text-primary">
                      {(prevalence * 100).toFixed(1)}%
                    </span>
                  </div>
                  <Slider
                    value={[prevalence]}
                    onValueChange={(v: any) => setPrevalence(Array.isArray(v) ? v[0] : v)}
                    min={0.001}
                    max={0.5}
                    step={0.001}
                  />
                  <p className="text-xs text-muted-foreground">
                    How common is the disease in the population?
                  </p>
                </div>

                <div className="space-y-2">
                  <div className="flex items-center justify-between text-sm">
                    <span className="font-medium">
                      Test sensitivity (true positive rate)
                    </span>
                    <span className="font-mono text-primary">
                      {(sensitivity * 100).toFixed(1)}%
                    </span>
                  </div>
                  <Slider
                    value={[sensitivity]}
                    onValueChange={(v: any) => setSensitivity(Array.isArray(v) ? v[0] : v)}
                    min={0.5}
                    max={1}
                    step={0.005}
                  />
                  <p className="text-xs text-muted-foreground">
                    If you have the disease, how likely does the test detect it?
                  </p>
                </div>

                <div className="space-y-2">
                  <div className="flex items-center justify-between text-sm">
                    <span className="font-medium">
                      Test specificity (true negative rate)
                    </span>
                    <span className="font-mono text-primary">
                      {(specificity * 100).toFixed(1)}%
                    </span>
                  </div>
                  <Slider
                    value={[specificity]}
                    onValueChange={(v: any) => setSpecificity(Array.isArray(v) ? v[0] : v)}
                    min={0.5}
                    max={1}
                    step={0.005}
                  />
                  <p className="text-xs text-muted-foreground">
                    If you don&apos;t have the disease, how likely does the test
                    correctly say negative?
                  </p>
                </div>
              </div>

              <Separator />

              {/* Results */}
              <div className="grid gap-4 sm:grid-cols-3">
                <div className="rounded-lg border bg-muted/30 p-4 text-center">
                  <p className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
                    P(Positive Test)
                  </p>
                  <p className="mt-1 text-2xl font-bold text-foreground">
                    {(medicalCalc.pPositive * 100).toFixed(2)}%
                  </p>
                </div>
                <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-4 text-center">
                  <p className="text-xs font-medium uppercase tracking-wider text-emerald-600 dark:text-emerald-400">
                    P(Disease | Positive)
                  </p>
                  <p className="mt-1 text-2xl font-bold text-emerald-600 dark:text-emerald-400">
                    {(medicalCalc.pDiseaseGivenPositive * 100).toFixed(2)}%
                  </p>
                </div>
                <div className="rounded-lg border border-red-500/30 bg-red-500/5 p-4 text-center">
                  <p className="text-xs font-medium uppercase tracking-wider text-red-600 dark:text-red-400">
                    P(No Disease | Positive)
                  </p>
                  <p className="mt-1 text-2xl font-bold text-red-600 dark:text-red-400">
                    {(medicalCalc.pNoDiseaseGivenPositive * 100).toFixed(2)}%
                  </p>
                </div>
              </div>

              {/* Bar Chart */}
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={medicalChartData}
                    margin={{ top: 10, right: 20, left: 0, bottom: 5 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                    <XAxis
                      dataKey="name"
                      tick={{ fontSize: 13 }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <YAxis
                      domain={[0, 100]}
                      tick={{ fontSize: 12 }}
                      tickFormatter={(v: any) => `${v}%`}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      formatter={(value: any) => [`${value.toFixed(2)}%`, "Probability"]}
                      contentStyle={{
                        backgroundColor: "hsl(var(--card))",
                        border: "1px solid hsl(var(--border))",
                        borderRadius: "8px",
                        fontSize: 13,
                      }}
                    />
                    <Bar
                      dataKey="probability"
                      fill="hsl(var(--primary))"
                      radius={[6, 6, 0, 0]}
                      maxBarSize={80}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              {/* Base rate fallacy callout */}
              <div className="rounded-lg border border-amber-500/30 bg-amber-500/5 p-4">
                <p className="mb-1 text-sm font-semibold text-amber-600 dark:text-amber-400">
                  The Base Rate Fallacy
                </p>
                <p className="text-sm text-foreground/80">
                  Try setting prevalence to{" "}
                  <strong>1%</strong> with sensitivity and specificity both at{" "}
                  <strong>99%</strong>. Even with an &quot;extremely
                  accurate&quot; test, a positive result only means about a{" "}
                  <strong>50%</strong> chance of actually having the disease.
                  When the disease is rare, most positive tests are false
                  positives. This is one of the most common reasoning errors in
                  medicine and everyday life.
                </p>
              </div>

              {/* Step-by-step calculation */}
              <div className="rounded-lg border bg-muted/20 p-4">
                <p className="mb-3 text-sm font-semibold text-foreground">
                  Step-by-step with your current values:
                </p>
                <div className="space-y-2 text-sm text-foreground/80">
                  <div className="flex flex-wrap items-center gap-1">
                    <InlineMath math="P(\text{Disease}) =" />
                    <span className="font-mono text-primary">
                      {prevalence.toFixed(4)}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-1">
                    <InlineMath math="P(+ \mid \text{Disease}) =" />
                    <span className="font-mono text-primary">
                      {sensitivity.toFixed(4)}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-1">
                    <InlineMath math="P(+ \mid \text{No Disease}) = 1 - \text{specificity} =" />
                    <span className="font-mono text-primary">
                      {(1 - specificity).toFixed(4)}
                    </span>
                  </div>
                  <Separator className="my-2" />
                  <div className="flex flex-wrap items-center gap-1">
                    <InlineMath math="P(+) = P(+|\text{D}) \cdot P(\text{D}) + P(+|\neg\text{D}) \cdot P(\neg\text{D}) =" />
                    <span className="font-mono text-primary">
                      {medicalCalc.pPositive.toFixed(6)}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-1">
                    <InlineMath math="P(\text{Disease} \mid +) = \frac{P(+|\text{D}) \cdot P(\text{D})}{P(+)} =" />
                    <span className="font-mono text-lg font-bold text-primary">
                      {(medicalCalc.pDiseaseGivenPositive * 100).toFixed(2)}%
                    </span>
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>

          {/* ===== Section 4: Prior-Posterior Visualization ===== */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center text-xl">
                <SectionNumber n={4} />
                Interactive: Bayesian Updating
              </CardTitle>
              <CardDescription>
                Watch a Beta prior transform into a posterior as you observe coin
                flips. This is the heart of Bayesian inference.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              <div className="grid gap-6 sm:grid-cols-2">
                {/* Alpha / Beta sliders */}
                <div className="space-y-4">
                  <div className="space-y-2">
                    <div className="flex items-center justify-between text-sm">
                      <span className="font-medium">
                        <InlineMath math="\alpha" /> (pseudo-heads)
                      </span>
                      <span className="font-mono text-primary">{alpha}</span>
                    </div>
                    <Slider
                      value={[alpha]}
                      onValueChange={(v: any) => setAlpha(Array.isArray(v) ? v[0] : v)}
                      min={0.1}
                      max={50}
                      step={0.1}
                    />
                  </div>
                  <div className="space-y-2">
                    <div className="flex items-center justify-between text-sm">
                      <span className="font-medium">
                        <InlineMath math="\beta" /> (pseudo-tails)
                      </span>
                      <span className="font-mono text-primary">{beta}</span>
                    </div>
                    <Slider
                      value={[beta]}
                      onValueChange={(v: any) => setBeta(Array.isArray(v) ? v[0] : v)}
                      min={0.1}
                      max={50}
                      step={0.1}
                    />
                  </div>
                </div>

                {/* Summary stats */}
                <div className="flex flex-col justify-center space-y-3">
                  <div className="rounded-lg border bg-muted/30 p-3">
                    <p className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
                      Distribution
                    </p>
                    <p className="mt-1 text-lg font-semibold">
                      <InlineMath
                        math={`\\text{Beta}(${alpha.toFixed(1)},\\, ${beta.toFixed(1)})`}
                      />
                    </p>
                  </div>
                  <div className="rounded-lg border bg-muted/30 p-3">
                    <p className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
                      Mean (expected probability of heads)
                    </p>
                    <p className="mt-1 text-lg font-bold text-primary">
                      {betaMean.toFixed(4)}
                    </p>
                  </div>
                  <div className="rounded-lg border bg-muted/30 p-3">
                    <p className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
                      Observations
                    </p>
                    <p className="mt-1 text-sm">
                      {alpha - 1 + (beta - 1) > 0 ? (
                        <>
                          <span className="font-mono font-bold text-emerald-600 dark:text-emerald-400">
                            {Math.max(0, alpha - 1).toFixed(0)}
                          </span>{" "}
                          heads,{" "}
                          <span className="font-mono font-bold text-red-600 dark:text-red-400">
                            {Math.max(0, beta - 1).toFixed(0)}
                          </span>{" "}
                          tails
                        </>
                      ) : (
                        <span className="text-muted-foreground">
                          None yet (uniform prior)
                        </span>
                      )}
                    </p>
                  </div>
                </div>
              </div>

              {/* Observe buttons */}
              <div className="flex flex-wrap gap-3">
                <Button onClick={observeHeads} variant="default">
                  Observe Heads (+1 to &alpha;)
                </Button>
                <Button onClick={observeTails} variant="secondary">
                  Observe Tails (+1 to &beta;)
                </Button>
                <Button onClick={resetBeta} variant="outline">
                  Reset to Uniform
                </Button>
              </div>

              {/* Area Chart */}
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart
                    data={betaData}
                    margin={{ top: 10, right: 20, left: 0, bottom: 5 }}
                  >
                    <defs>
                      <linearGradient
                        id="betaGradient"
                        x1="0"
                        y1="0"
                        x2="0"
                        y2="1"
                      >
                        <stop
                          offset="0%"
                          stopColor="hsl(var(--primary))"
                          stopOpacity={0.4}
                        />
                        <stop
                          offset="100%"
                          stopColor="hsl(var(--primary))"
                          stopOpacity={0.02}
                        />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                    <XAxis
                      dataKey="x"
                      type="number"
                      domain={[0, 1]}
                      tick={{ fontSize: 12 }}
                      tickFormatter={(v: any) => v.toFixed(1)}
                      axisLine={false}
                      tickLine={false}
                      label={{
                        value: "θ (probability of heads)",
                        position: "insideBottom",
                        offset: -2,
                        style: { fontSize: 12, fill: "hsl(var(--muted-foreground))" },
                      }}
                    />
                    <YAxis
                      tick={{ fontSize: 12 }}
                      axisLine={false}
                      tickLine={false}
                      label={{
                        value: "Density",
                        angle: -90,
                        position: "insideLeft",
                        style: { fontSize: 12, fill: "hsl(var(--muted-foreground))" },
                      }}
                    />
                    <Tooltip
                      formatter={(value: any) => [value.toFixed(4), "PDF"]}
                      labelFormatter={(label: any) => `θ = ${label}`}
                      contentStyle={{
                        backgroundColor: "hsl(var(--card))",
                        border: "1px solid hsl(var(--border))",
                        borderRadius: "8px",
                        fontSize: 13,
                      }}
                    />
                    <Area
                      type="monotone"
                      dataKey="pdf"
                      stroke="hsl(var(--primary))"
                      strokeWidth={2}
                      fill="url(#betaGradient)"
                      isAnimationActive={false}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>

              <div className="rounded-lg border border-blue-500/30 bg-blue-500/5 p-4">
                <p className="mb-1 text-sm font-semibold text-blue-600 dark:text-blue-400">
                  Try it
                </p>
                <p className="text-sm text-foreground/80">
                  Start with the uniform prior{" "}
                  <InlineMath math="\text{Beta}(1,1)" /> and click
                  &quot;Observe Heads&quot; seven times, then &quot;Observe
                  Tails&quot; three times. Watch the distribution shift right
                  and become narrower. This is exactly what PyMC does
                  internally&mdash;it starts with your prior and updates it with
                  data to produce a posterior.
                </p>
              </div>
            </CardContent>
          </Card>

          {/* ===== Section 5: Key Takeaways ===== */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center text-xl">
                <SectionNumber n={5} />
                Key Takeaways
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div className="flex flex-wrap gap-2">
                {[
                  "Prior + Data = Posterior",
                  "More data narrows uncertainty",
                  "Priors matter most with little data",
                  "Base rates are crucial",
                  "All probabilities are conditional",
                  "Bayesian updating is sequential",
                ].map((takeaway) => (
                  <Badge key={takeaway} variant="secondary" className="px-3 py-1.5 text-sm">
                    {takeaway}
                  </Badge>
                ))}
              </div>

              <Separator className="my-6" />

              <div className="space-y-4 text-sm leading-relaxed text-foreground/80">
                <p>
                  <strong className="text-foreground">1. Prior + Data = Posterior.</strong>{" "}
                  Bayes&apos; Theorem is the formal rule for combining what you
                  already believe with new evidence to produce an updated
                  belief.
                </p>
                <p>
                  <strong className="text-foreground">2. More data narrows uncertainty.</strong>{" "}
                  As you observed with the Beta distribution, each new data
                  point makes the posterior more concentrated around the true
                  value.
                </p>
                <p>
                  <strong className="text-foreground">3. Priors matter most with little data.</strong>{" "}
                  With only a few observations, your prior has a big influence.
                  With thousands of data points, the data overwhelms any
                  reasonable prior.
                </p>
                <p>
                  <strong className="text-foreground">4. Base rates are crucial.</strong>{" "}
                  The medical test example shows that ignoring base rates
                  (prevalence) leads to wildly incorrect conclusions about
                  test results.
                </p>
              </div>
            </CardContent>
          </Card>

          {/* ===== Section 6: Code Preview ===== */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center text-xl">
                <SectionNumber n={6} />
                Code Preview: PyMC
              </CardTitle>
              <CardDescription>
                Here is how the coin-flip model looks in PyMC&mdash;the
                probabilistic programming library you will use throughout this
                course.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <Tabs defaultValue="code">
                <TabsList>
                  <TabsTrigger value="code">PyMC Model</TabsTrigger>
                  <TabsTrigger value="explanation">Line-by-line</TabsTrigger>
                </TabsList>

                <TabsContent value="code" className="mt-4">
                  <pre className="overflow-x-auto rounded-lg border bg-zinc-950 p-4 text-sm leading-relaxed text-zinc-100">
                    <code>{`import pymc as pm
import numpy as np

# Observed data: 7 heads out of 10 flips
data = np.array([1,1,1,1,1,1,1,0,0,0])

with pm.Model() as coin_model:
    # Prior: Beta(1,1) = Uniform
    theta = pm.Beta('theta', alpha=1, beta=1)
    # Likelihood
    obs = pm.Bernoulli('obs', p=theta, observed=data)
    # Sample posterior
    trace = pm.sample(2000)

pm.plot_posterior(trace)`}</code>
                  </pre>
                </TabsContent>

                <TabsContent value="explanation" className="mt-4">
                  <div className="space-y-3 text-sm leading-relaxed text-foreground/80">
                    <div className="rounded-lg border bg-muted/20 p-3">
                      <code className="text-xs text-primary">
                        theta = pm.Beta(&apos;theta&apos;, alpha=1, beta=1)
                      </code>
                      <p className="mt-1">
                        Defines the <strong>prior</strong>. A{" "}
                        <InlineMath math="\text{Beta}(1,1)" /> distribution is
                        uniform on [0, 1], meaning we start with no preference
                        for any value of the coin&apos;s bias.
                      </p>
                    </div>
                    <div className="rounded-lg border bg-muted/20 p-3">
                      <code className="text-xs text-primary">
                        obs = pm.Bernoulli(&apos;obs&apos;, p=theta,
                        observed=data)
                      </code>
                      <p className="mt-1">
                        Defines the <strong>likelihood</strong>. Each flip is
                        modelled as a Bernoulli trial with success probability{" "}
                        <InlineMath math="\theta" />. The{" "}
                        <code>observed=data</code> argument locks in our
                        actual observations.
                      </p>
                    </div>
                    <div className="rounded-lg border bg-muted/20 p-3">
                      <code className="text-xs text-primary">
                        trace = pm.sample(2000)
                      </code>
                      <p className="mt-1">
                        Runs <strong>MCMC sampling</strong> to draw 2000
                        samples from the posterior distribution. PyMC
                        automatically uses the NUTS sampler for continuous
                        parameters.
                      </p>
                    </div>
                    <div className="rounded-lg border bg-muted/20 p-3">
                      <code className="text-xs text-primary">
                        pm.plot_posterior(trace)
                      </code>
                      <p className="mt-1">
                        Plots the <strong>posterior distribution</strong> of{" "}
                        <InlineMath math="\theta" />. With 7 heads out of 10,
                        you should see the posterior centred around 0.7, which
                        matches{" "}
                        <InlineMath math="\text{Beta}(8,4)" />.
                      </p>
                    </div>
                  </div>
                </TabsContent>
              </Tabs>

              <div className="mt-6 rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-4">
                <p className="mb-1 text-sm font-semibold text-emerald-600 dark:text-emerald-400">
                  Connection to the interactive demo above
                </p>
                <p className="text-sm text-foreground/80">
                  The coin flip model above is identical to what you explored in
                  Section 4. A{" "}
                  <InlineMath math="\text{Beta}(1,1)" /> prior updated with 7
                  heads and 3 tails gives a{" "}
                  <InlineMath math="\text{Beta}(8,4)" /> posterior. Try setting{" "}
                  <InlineMath math="\alpha=8" /> and{" "}
                  <InlineMath math="\beta=4" /> in the sliders above to see the
                  exact posterior that PyMC would compute.
                </p>
              </div>
            </CardContent>
          </Card>
        </div>

        {/* Footer */}
        <footer className="mt-12 text-center text-sm text-muted-foreground">
          <p>
            Lesson 1 of{" "}
            <span className="font-semibold text-foreground">
              PyMC &amp; Bayesian Statistics
            </span>
          </p>
          <p className="mt-1">Next up: Lesson 2 &mdash; Probability Distributions</p>
        </footer>
      </div>
    </div>
  );
}
