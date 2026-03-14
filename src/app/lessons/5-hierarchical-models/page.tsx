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
  LineChart,
  Line,
  BarChart,
  Bar,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
  Legend,
} from "recharts";
import "katex/dist/katex.min.css";
import { InlineMath, BlockMath } from "react-katex";

// ─── Baseball Player Data ───────────────────────────────────────────────────

interface Player {
  name: string;
  atBats: number;
  hits: number;
  trueRate: number;
}

const PLAYERS: Player[] = [
  { name: "Player A", atBats: 10, hits: 4, trueRate: 0.280 },
  { name: "Player B", atBats: 25, hits: 5, trueRate: 0.250 },
  { name: "Player C", atBats: 50, hits: 18, trueRate: 0.300 },
  { name: "Player D", atBats: 100, hits: 22, trueRate: 0.260 },
  { name: "Player E", atBats: 200, hits: 58, trueRate: 0.275 },
  { name: "Player F", atBats: 300, hits: 84, trueRate: 0.270 },
  { name: "Player G", atBats: 400, hits: 100, trueRate: 0.255 },
  { name: "Player H", atBats: 500, hits: 140, trueRate: 0.285 },
];

const GROUP_MEAN = PLAYERS.reduce((s, p) => s + p.hits / p.atBats, 0) / PLAYERS.length;

// ─── Partial Pooling Computation ────────────────────────────────────────────

function computeEstimates(players: Player[], priorStrength: number) {
  const totalHits = players.reduce((s, p) => s + p.hits, 0);
  const totalAB = players.reduce((s, p) => s + p.atBats, 0);
  const pooledMean = totalHits / totalAB;

  return players.map((p) => {
    const noPooling = p.hits / p.atBats;
    const completePooling = pooledMean;
    // Partial pooling: weighted average of individual and group mean
    // Weight toward group mean is proportional to priorStrength / (priorStrength + atBats)
    const shrinkageWeight = priorStrength / (priorStrength + p.atBats);
    const partialPooling = shrinkageWeight * pooledMean + (1 - shrinkageWeight) * noPooling;

    return {
      name: p.name,
      atBats: p.atBats,
      hits: p.hits,
      noPooling: parseFloat(noPooling.toFixed(4)),
      completePooling: parseFloat(completePooling.toFixed(4)),
      partialPooling: parseFloat(partialPooling.toFixed(4)),
      shrinkage: parseFloat(shrinkageWeight.toFixed(4)),
    };
  });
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
        /\b(pm|np|az|plt)\b/g,
        '<span class="text-blue-300">$1</span>'
      )
      .replace(
        /\b(Normal|HalfNormal|Binomial|Model|sample|summary|plot_posterior|plot_forest|sigmoid|math)\b/g,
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
        /\b(\d+\.?\d*)\b/g,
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

// ─── DAG Node Component ─────────────────────────────────────────────────────

function DagNode({
  label,
  sub,
  x,
  y,
  observed,
}: {
  label: string;
  sub?: string;
  x: number;
  y: number;
  observed?: boolean;
}) {
  return (
    <g>
      <circle
        cx={x}
        cy={y}
        r={28}
        fill={observed ? "hsl(var(--muted))" : "none"}
        stroke="hsl(var(--primary))"
        strokeWidth={2}
      />
      <text
        x={x}
        y={sub ? y - 4 : y + 5}
        textAnchor="middle"
        fill="hsl(var(--foreground))"
        fontSize={16}
        fontStyle="italic"
      >
        {label}
      </text>
      {sub && (
        <text
          x={x}
          y={y + 14}
          textAnchor="middle"
          fill="hsl(var(--muted-foreground))"
          fontSize={11}
        >
          {sub}
        </text>
      )}
    </g>
  );
}

function DagArrow({ x1, y1, x2, y2 }: { x1: number; y1: number; x2: number; y2: number }) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.sqrt(dx * dx + dy * dy);
  const nx = dx / len;
  const ny = dy / len;
  const sx = x1 + nx * 30;
  const sy = y1 + ny * 30;
  const ex = x2 - nx * 30;
  const ey = y2 - ny * 30;

  return (
    <line
      x1={sx}
      y1={sy}
      x2={ex}
      y2={ey}
      stroke="hsl(var(--muted-foreground))"
      strokeWidth={1.5}
      markerEnd="url(#arrowhead)"
    />
  );
}

// ─── Main Page Component ────────────────────────────────────────────────────

export default function HierarchicalModelsPage() {
  const [priorStrength, setPriorStrength] = useState(50);
  const [activeTab, setActiveTab] = useState("partial");

  const estimates = useMemo(
    () => computeEstimates(PLAYERS, priorStrength),
    [priorStrength]
  );

  const pooledMean = useMemo(() => {
    const totalHits = PLAYERS.reduce((s, p) => s + p.hits, 0);
    const totalAB = PLAYERS.reduce((s, p) => s + p.atBats, 0);
    return totalHits / totalAB;
  }, []);

  // Data for shrinkage scatter plot
  const shrinkageData = useMemo(
    () =>
      estimates.map((e) => ({
        name: e.name,
        x: e.noPooling,
        y: e.partialPooling,
        atBats: e.atBats,
        shrinkage: e.shrinkage,
      })),
    [estimates]
  );

  // Data for the bar chart comparison
  const barData = useMemo(
    () =>
      estimates.map((e) => ({
        name: e.name.replace("Player ", ""),
        atBats: e.atBats,
        noPooling: e.noPooling,
        completePooling: e.completePooling,
        partialPooling: e.partialPooling,
      })),
    [estimates]
  );

  // Prior distribution curve
  const priorCurveData = useMemo(() => {
    const mean = pooledMean;
    const variance = 1 / priorStrength;
    const sd = Math.sqrt(variance) * 0.3;
    const points: { x: number; y: number }[] = [];
    for (let i = 0; i <= 200; i++) {
      const x = 0.05 + (i / 200) * 0.45;
      const z = (x - mean) / sd;
      const y = Math.exp(-0.5 * z * z) / (sd * Math.sqrt(2 * Math.PI));
      points.push({ x: parseFloat(x.toFixed(3)), y: parseFloat(y.toFixed(4)) });
    }
    return points;
  }, [priorStrength, pooledMean]);

  return (
    <div className="mx-auto max-w-4xl space-y-8 px-4 py-10">
      {/* Header */}
      <div>
        <div className="flex items-center gap-3 mb-2">
          <Badge variant="outline" className="text-sm">
            Lesson 5
          </Badge>
          <Badge variant="secondary">Intermediate</Badge>
        </div>
        <h1 className="text-4xl font-bold tracking-tight">Hierarchical Models</h1>
        <p className="text-muted-foreground mt-2 text-lg">
          Learn how multilevel Bayesian models borrow strength across groups to produce
          better estimates than analyzing each group in isolation.
        </p>
      </div>

      <Separator />

      {/* ── Section 1: Why Hierarchical? ─────────────────────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>Why Hierarchical?</CardTitle>
          <CardDescription>
            The baseball batting averages problem
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <p className="text-sm leading-relaxed">
            Imagine you want to estimate the batting average of 8 baseball players early in
            the season. Some players have only had 10 at-bats, while others have had 500.
          </p>
          <p className="text-sm leading-relaxed">
            A player who went 4-for-10 has a raw batting average of{" "}
            <InlineMath math=".400" />, but is he really that good? Probably not &mdash; with
            only 10 at-bats, the estimate is extremely noisy. Meanwhile, a player who went
            140-for-500 (<InlineMath math=".280" />) gives us much more confidence.
          </p>
          <p className="text-sm leading-relaxed">
            Hierarchical models solve this by{" "}
            <span className="font-semibold text-blue-400">borrowing strength</span> across
            players. The key insight: all these players are professional baseball players, so
            their true batting averages are probably somewhat similar. We can use that shared
            structure to improve noisy individual estimates.
          </p>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {PLAYERS.map((p) => (
              <div
                key={p.name}
                className="rounded-lg border border-border bg-card p-3 text-center"
              >
                <div className="text-xs text-muted-foreground">{p.name}</div>
                <div className="text-lg font-bold">
                  {(p.hits / p.atBats).toFixed(3)}
                </div>
                <div className="text-xs text-muted-foreground">
                  {p.hits}/{p.atBats} AB
                </div>
              </div>
            ))}
          </div>

          <p className="text-sm text-muted-foreground italic">
            Notice: Player A&apos;s .400 average looks impressive, but it&apos;s based on only 10
            at-bats. Should we really trust it as much as Player H&apos;s .280 from 500 at-bats?
          </p>
        </CardContent>
      </Card>

      {/* ── Section 2: Partial Pooling ───────────────────────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>Three Approaches to Estimation</CardTitle>
          <CardDescription>
            No pooling, complete pooling, and the hierarchical sweet spot
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <Tabs value={activeTab} onValueChange={setActiveTab}>
            <TabsList className="w-full grid grid-cols-3">
              <TabsTrigger value="no">No Pooling</TabsTrigger>
              <TabsTrigger value="complete">Complete Pooling</TabsTrigger>
              <TabsTrigger value="partial">Partial Pooling</TabsTrigger>
            </TabsList>

            <TabsContent value="no" className="space-y-3 mt-4">
              <p className="text-sm">
                <span className="font-semibold">No pooling</span> means estimating each
                player independently: <InlineMath math="\hat{\theta}_i = h_i / n_i" />.
                Simple, but estimates for players with few at-bats are very noisy.
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={barData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                    <XAxis dataKey="name" stroke="hsl(var(--muted-foreground))" fontSize={12} />
                    <YAxis
                      domain={[0.15, 0.45]}
                      stroke="hsl(var(--muted-foreground))"
                      fontSize={12}
                      tickFormatter={(v: any) => v.toFixed(2)}
                    />
                    <Tooltip
                      contentStyle={{
                        background: "hsl(var(--card))",
                        border: "1px solid hsl(var(--border))",
                        borderRadius: "8px",
                      }}
                      formatter={(value: any) => [parseFloat(value).toFixed(3), "Avg"]}
                      labelFormatter={(label: any) => `Player ${label}`}
                    />
                    <ReferenceLine
                      y={pooledMean}
                      stroke="hsl(var(--muted-foreground))"
                      strokeDasharray="3 3"
                      label={{ value: "Grand Mean", position: "right", fill: "hsl(var(--muted-foreground))", fontSize: 11 }}
                    />
                    <Bar dataKey="noPooling" fill="#f97316" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <p className="text-xs text-muted-foreground">
                Notice how Player A (10 AB) has an extreme estimate of .400, far from the group.
              </p>
            </TabsContent>

            <TabsContent value="complete" className="space-y-3 mt-4">
              <p className="text-sm">
                <span className="font-semibold">Complete pooling</span> ignores individual
                differences entirely: every player gets the same estimate{" "}
                <InlineMath math={`\\hat{\\theta} = ${pooledMean.toFixed(3)}`} />.
                Stable, but wrong &mdash; players genuinely differ.
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={barData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                    <XAxis dataKey="name" stroke="hsl(var(--muted-foreground))" fontSize={12} />
                    <YAxis
                      domain={[0.15, 0.45]}
                      stroke="hsl(var(--muted-foreground))"
                      fontSize={12}
                      tickFormatter={(v: any) => v.toFixed(2)}
                    />
                    <Tooltip
                      contentStyle={{
                        background: "hsl(var(--card))",
                        border: "1px solid hsl(var(--border))",
                        borderRadius: "8px",
                      }}
                      formatter={(value: any) => [parseFloat(value).toFixed(3), "Avg"]}
                      labelFormatter={(label: any) => `Player ${label}`}
                    />
                    <Bar dataKey="completePooling" fill="#3b82f6" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <p className="text-xs text-muted-foreground">
                Every player gets the identical estimate. Information about individual differences is lost.
              </p>
            </TabsContent>

            <TabsContent value="partial" className="space-y-3 mt-4">
              <p className="text-sm">
                <span className="font-semibold">Partial pooling</span> (hierarchical model)
                finds the sweet spot: players with more data keep estimates close to their raw
                average, while players with less data get &ldquo;shrunk&rdquo; toward the group mean.
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={barData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                    <XAxis dataKey="name" stroke="hsl(var(--muted-foreground))" fontSize={12} />
                    <YAxis
                      domain={[0.15, 0.45]}
                      stroke="hsl(var(--muted-foreground))"
                      fontSize={12}
                      tickFormatter={(v: any) => v.toFixed(2)}
                    />
                    <Tooltip
                      contentStyle={{
                        background: "hsl(var(--card))",
                        border: "1px solid hsl(var(--border))",
                        borderRadius: "8px",
                      }}
                      formatter={(value: any, name: any) => {
                        const label = name === "partialPooling" ? "Hierarchical" : "Raw";
                        return [parseFloat(value).toFixed(3), label];
                      }}
                      labelFormatter={(label: any) => `Player ${label}`}
                    />
                    <Legend
                      formatter={(value: any) =>
                        value === "noPooling" ? "Raw (No Pooling)" : "Hierarchical (Partial Pooling)"
                      }
                    />
                    <ReferenceLine
                      y={pooledMean}
                      stroke="hsl(var(--muted-foreground))"
                      strokeDasharray="3 3"
                    />
                    <Bar dataKey="noPooling" fill="#f9731644" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                    <Bar dataKey="partialPooling" fill="#10b981" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </TabsContent>
          </Tabs>

          <Separator />

          {/* Prior Strength Slider */}
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <label className="text-sm font-medium">
                Prior Strength (group-level precision)
              </label>
              <Badge variant="outline" className="font-mono">
                {priorStrength}
              </Badge>
            </div>
            <Slider
              min={1}
              max={200}
              step={1}
              value={[priorStrength]}
              onValueChange={(v: any) =>
                setPriorStrength(Array.isArray(v) ? v[0] : v)
              }
            />
            <div className="flex justify-between text-xs text-muted-foreground">
              <span>Weak prior (trust individual data)</span>
              <span>Strong prior (trust group mean)</span>
            </div>
            <p className="text-sm text-muted-foreground">
              The prior strength controls how much each player&apos;s estimate is pulled toward the
              group mean. With a weak prior (low values), estimates stay close to the raw data.
              With a strong prior, all estimates converge toward the group average.
            </p>
          </div>

          {/* Prior Distribution Curve */}
          <div className="space-y-2">
            <p className="text-sm font-medium">Group-Level Prior Distribution</p>
            <div className="h-48">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={priorCurveData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                  <XAxis
                    dataKey="x"
                    stroke="hsl(var(--muted-foreground))"
                    fontSize={12}
                    tickFormatter={(v: any) => parseFloat(v).toFixed(2)}
                  />
                  <YAxis stroke="hsl(var(--muted-foreground))" fontSize={12} />
                  <Tooltip
                    contentStyle={{
                      background: "hsl(var(--card))",
                      border: "1px solid hsl(var(--border))",
                      borderRadius: "8px",
                    }}
                    formatter={(value: any) => [parseFloat(value).toFixed(2), "Density"]}
                    labelFormatter={(label: any) => `Avg: ${parseFloat(label).toFixed(3)}`}
                  />
                  <ReferenceLine
                    x={parseFloat(pooledMean.toFixed(3))}
                    stroke="#10b981"
                    strokeDasharray="3 3"
                    label={{ value: "Group Mean", position: "top", fill: "#10b981", fontSize: 11 }}
                  />
                  <Area
                    type="monotone"
                    dataKey="y"
                    stroke="#8b5cf6"
                    fill="#8b5cf680"
                    isAnimationActive={false}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
            <p className="text-xs text-muted-foreground">
              As prior strength increases, the group-level distribution narrows, pulling all estimates
              more tightly toward the group mean.
            </p>
          </div>

          {/* Mathematical Formula */}
          <div className="rounded-lg border border-border bg-muted/30 p-4 space-y-2">
            <p className="text-sm font-medium">The Partial Pooling Formula</p>
            <BlockMath
              math={`\\hat{\\theta}_i^{\\text{partial}} = \\underbrace{\\frac{\\kappa}{\\kappa + n_i}}_{\\text{shrinkage}} \\cdot \\bar{\\theta} + \\underbrace{\\frac{n_i}{\\kappa + n_i}}_{\\text{data weight}} \\cdot \\hat{\\theta}_i^{\\text{raw}}`}
            />
            <p className="text-sm text-muted-foreground">
              where <InlineMath math="\kappa" /> is the prior strength (currently{" "}
              <InlineMath math={`${priorStrength}`} />),{" "}
              <InlineMath math="n_i" /> is the number of at-bats, and{" "}
              <InlineMath math="\bar{\theta}" /> is the group mean.
              Players with fewer at-bats get shrunk more toward the group mean.
            </p>
          </div>
        </CardContent>
      </Card>

      {/* ── Section 3: The Shrinkage Effect ──────────────────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>The Shrinkage Effect</CardTitle>
          <CardDescription>
            How hierarchical estimates compare to raw individual estimates
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <p className="text-sm leading-relaxed">
            The scatter plot below compares each player&apos;s raw estimate (x-axis) to their
            hierarchical estimate (y-axis). Points above the diagonal were shrunk downward;
            points below were shrunk upward. The further a point is from the diagonal, the
            more shrinkage occurred.
          </p>

          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 30, bottom: 10, left: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                <XAxis
                  dataKey="x"
                  name="Raw Estimate"
                  type="number"
                  domain={[0.15, 0.45]}
                  stroke="hsl(var(--muted-foreground))"
                  fontSize={12}
                  tickFormatter={(v: any) => parseFloat(v).toFixed(2)}
                  label={{ value: "Raw (No Pooling)", position: "bottom", offset: -2, fill: "hsl(var(--muted-foreground))", fontSize: 12 }}
                />
                <YAxis
                  dataKey="y"
                  name="Hierarchical Estimate"
                  type="number"
                  domain={[0.15, 0.45]}
                  stroke="hsl(var(--muted-foreground))"
                  fontSize={12}
                  tickFormatter={(v: any) => parseFloat(v).toFixed(2)}
                  label={{ value: "Hierarchical", angle: -90, position: "insideLeft", fill: "hsl(var(--muted-foreground))", fontSize: 12 }}
                />
                <Tooltip
                  contentStyle={{
                    background: "hsl(var(--card))",
                    border: "1px solid hsl(var(--border))",
                    borderRadius: "8px",
                  }}
                  formatter={(value: any, name: any) => [parseFloat(value).toFixed(3), name]}
                  labelFormatter={(label: any) => `${label}`}
                />
                <ReferenceLine
                  segment={[{ x: 0.15, y: 0.15 }, { x: 0.45, y: 0.45 }]}
                  stroke="hsl(var(--muted-foreground))"
                  strokeDasharray="5 5"
                  strokeWidth={1}
                />
                <ReferenceLine
                  y={pooledMean}
                  stroke="#10b981"
                  strokeDasharray="3 3"
                  strokeWidth={1}
                />
                <Scatter
                  data={shrinkageData}
                  fill="#8b5cf6"
                  isAnimationActive={false}
                >
                  {shrinkageData.map((entry, index) => (
                    <circle
                      key={index}
                      r={Math.max(4, Math.log(entry.atBats) * 2)}
                    />
                  ))}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {estimates.map((e) => (
              <div
                key={e.name}
                className="rounded-lg border border-border bg-card p-2 text-center"
              >
                <div className="text-xs text-muted-foreground">{e.name}</div>
                <div className="text-xs">
                  <span className="text-orange-400">{e.noPooling.toFixed(3)}</span>
                  {" → "}
                  <span className="text-emerald-400">{e.partialPooling.toFixed(3)}</span>
                </div>
                <div className="text-xs text-muted-foreground">
                  Shrinkage: {(e.shrinkage * 100).toFixed(0)}%
                </div>
              </div>
            ))}
          </div>

          <p className="text-sm text-muted-foreground">
            <span className="font-semibold">Key insight:</span> Shrinkage is strongest for
            players with the fewest at-bats. Player A (10 AB) gets shrunk by{" "}
            {(estimates[0].shrinkage * 100).toFixed(0)}%, while Player H (500 AB) gets shrunk
            by only {(estimates[7].shrinkage * 100).toFixed(0)}%. This is exactly what we
            want: uncertain estimates get regularized more.
          </p>
        </CardContent>
      </Card>

      {/* ── Section 4: Model Structure ───────────────────────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>Model Structure</CardTitle>
          <CardDescription>
            The directed acyclic graph (DAG) of a hierarchical model
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <p className="text-sm leading-relaxed">
            A hierarchical model has multiple levels of parameters. The{" "}
            <span className="font-semibold text-purple-400">hyperparameters</span> (top level)
            describe the population, while{" "}
            <span className="font-semibold text-blue-400">group-level parameters</span>{" "}
            describe individual players. Data flows from top to bottom; inference flows from
            bottom to top.
          </p>

          {/* DAG Visualization */}
          <div className="flex justify-center">
            <svg width={360} height={300} className="overflow-visible">
              <defs>
                <marker
                  id="arrowhead"
                  markerWidth="10"
                  markerHeight="7"
                  refX="9"
                  refY="3.5"
                  orient="auto"
                >
                  <polygon
                    points="0 0, 10 3.5, 0 7"
                    fill="hsl(var(--muted-foreground))"
                  />
                </marker>
              </defs>

              {/* Arrows */}
              <DagArrow x1={140} y1={50} x2={140} y2={140} />
              <DagArrow x1={220} y1={50} x2={220} y2={140} />
              <DagArrow x1={180} y1={160} x2={180} y2={240} />

              {/* Plate */}
              <rect
                x={60}
                y={110}
                width={240}
                height={170}
                rx={8}
                fill="none"
                stroke="hsl(var(--border))"
                strokeWidth={1.5}
                strokeDasharray="6 3"
              />
              <text
                x={280}
                y={270}
                fill="hsl(var(--muted-foreground))"
                fontSize={12}
                fontStyle="italic"
              >
                i = 1..N
              </text>

              {/* Nodes */}
              <DagNode label="μ" sub="hyperprior" x={140} y={50} />
              <DagNode label="σ" sub="hyperprior" x={220} y={50} />
              <DagNode label="θᵢ" sub="player ability" x={180} y={150} />
              <DagNode label="yᵢ" sub="observed hits" x={180} y={250} observed />
            </svg>
          </div>

          <div className="space-y-3">
            <div className="rounded-lg border border-purple-500/30 bg-purple-500/5 p-3">
              <p className="text-sm">
                <span className="font-semibold text-purple-400">Hyperpriors (Population Level):</span>{" "}
                <InlineMath math="\mu \sim \text{Normal}(0.27, 0.1)" /> and{" "}
                <InlineMath math="\sigma \sim \text{HalfNormal}(0.1)" />.
                These describe the overall population of batting averages.
              </p>
            </div>
            <div className="rounded-lg border border-blue-500/30 bg-blue-500/5 p-3">
              <p className="text-sm">
                <span className="font-semibold text-blue-400">Group Parameters:</span>{" "}
                <InlineMath math="\theta_i \sim \text{Normal}(\mu, \sigma)" /> for each
                player <InlineMath math="i" />. Each player&apos;s ability is drawn from the
                population distribution.
              </p>
            </div>
            <div className="rounded-lg border border-green-500/30 bg-green-500/5 p-3">
              <p className="text-sm">
                <span className="font-semibold text-green-400">Observations:</span>{" "}
                <InlineMath math="y_i \sim \text{Binomial}(n_i, \text{sigmoid}(\theta_i))" />.
                The observed hits given at-bats and player ability.
              </p>
            </div>
          </div>

          <p className="text-sm text-muted-foreground">
            The crucial difference from non-hierarchical models: the{" "}
            <InlineMath math="\theta_i" /> parameters share a common parent distribution.
            This is what enables information to flow between groups &mdash; learning about
            one player tells us something about all players through the shared{" "}
            <InlineMath math="\mu" /> and <InlineMath math="\sigma" />.
          </p>
        </CardContent>
      </Card>

      {/* ── Section 5: PyMC Code ─────────────────────────────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>PyMC Implementation</CardTitle>
          <CardDescription>
            Building a hierarchical model in PyMC
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <p className="text-sm leading-relaxed">
            Here is the complete hierarchical model in PyMC. Notice how the structure mirrors
            the DAG above: hyperpriors at the top, group-level parameters in the middle,
            and the likelihood at the bottom.
          </p>

          <PythonCode
            code={`import pymc as pm
import numpy as np
import arviz as az

# Data
player_names = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
at_bats = np.array([10, 25, 50, 100, 200, 300, 400, 500])
hits = np.array([4, 5, 18, 22, 58, 84, 100, 140])
n_players = len(player_names)

with pm.Model() as hierarchical_model:
    # Hyperpriors (population-level)
    mu = pm.Normal('mu', mu=0.27, sigma=0.1)
    sigma = pm.HalfNormal('sigma', sigma=0.1)

    # Group-level parameters (one per player)
    theta = pm.Normal('theta', mu=mu, sigma=sigma, shape=n_players)

    # Transform to probability scale
    p = pm.math.sigmoid(theta)

    # Likelihood
    obs = pm.Binomial('obs', n=at_bats, p=p, observed=hits)

    # Sample from the posterior
    trace = pm.sample(2000, tune=1000, random_seed=42)`}
          />

          <Separator />

          <p className="text-sm font-medium">Analyzing the Results</p>

          <PythonCode
            code={`# Summary statistics
az.summary(trace, var_names=['mu', 'sigma', 'theta'])

# Forest plot - see how estimates are shrunk
az.plot_forest(trace, var_names=['theta'],
               combined=True, figsize=(8, 4))
plt.title('Hierarchical Estimates (Partial Pooling)')

# Compare to raw batting averages
raw_avg = hits / at_bats
posterior_means = trace.posterior['theta'].mean(dim=['chain', 'draw'])
shrinkage = raw_avg - pm.math.sigmoid(posterior_means).eval()
print('Shrinkage per player:', shrinkage)`}
          />

          <div className="rounded-lg border border-border bg-muted/30 p-4">
            <p className="text-sm font-medium mb-2">Understanding the Code</p>
            <ul className="space-y-2 text-sm text-muted-foreground">
              <li>
                <InlineMath math="\mu" /> and <InlineMath math="\sigma" /> are the{" "}
                <span className="text-purple-400">hyperpriors</span> &mdash; they describe the
                population distribution of all player abilities
              </li>
              <li>
                <code className="text-xs bg-gray-800 px-1 rounded">shape=n_players</code>{" "}
                creates one <InlineMath math="\theta_i" /> per player, all sharing the same
                parent distribution
              </li>
              <li>
                <code className="text-xs bg-gray-800 px-1 rounded">pm.math.sigmoid</code>{" "}
                maps the unbounded <InlineMath math="\theta" /> to a probability in{" "}
                <InlineMath math="[0, 1]" />
              </li>
              <li>
                The <code className="text-xs bg-gray-800 px-1 rounded">Binomial</code>{" "}
                likelihood connects the model to the observed hit counts
              </li>
            </ul>
          </div>
        </CardContent>
      </Card>

      {/* ── Section 6: Key Takeaways ─────────────────────────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>Key Takeaways</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-4 space-y-1">
              <p className="text-sm font-semibold text-emerald-400">Partial Pooling</p>
              <p className="text-xs text-muted-foreground">
                Hierarchical models automatically find the right balance between trusting
                individual data and the group average. Groups with more data keep their
                individual character; groups with less data lean on the group.
              </p>
            </div>
            <div className="rounded-lg border border-blue-500/30 bg-blue-500/5 p-4 space-y-1">
              <p className="text-sm font-semibold text-blue-400">Shrinkage</p>
              <p className="text-xs text-muted-foreground">
                Extreme estimates from small samples get &ldquo;shrunk&rdquo; toward the group mean.
                This is a feature, not a bug &mdash; it produces better predictions on new data
                (lower mean squared error).
              </p>
            </div>
            <div className="rounded-lg border border-purple-500/30 bg-purple-500/5 p-4 space-y-1">
              <p className="text-sm font-semibold text-purple-400">Information Sharing</p>
              <p className="text-xs text-muted-foreground">
                The shared hyperpriors (<InlineMath math="\mu, \sigma" />) act as a channel
                through which groups inform each other. Learning about one group updates the
                population parameters, which in turn updates all other group estimates.
              </p>
            </div>
            <div className="rounded-lg border border-orange-500/30 bg-orange-500/5 p-4 space-y-1">
              <p className="text-sm font-semibold text-orange-400">When to Use</p>
              <p className="text-xs text-muted-foreground">
                Use hierarchical models whenever you have grouped data with varying sample
                sizes: students in schools, patients in hospitals, items in categories,
                measurements across time periods.
              </p>
            </div>
          </div>

          <Separator />

          <div className="rounded-lg border border-border bg-muted/30 p-4">
            <p className="text-sm">
              <span className="font-semibold">The core insight:</span>{" "}
              Hierarchical models respect the structure of your data. Instead of treating
              groups as completely independent (no pooling) or completely identical (complete
              pooling), they learn the right degree of similarity from the data itself. The
              result is more accurate, more honest estimates &mdash; especially for groups
              where data is scarce.
            </p>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
