import { useMemo, useState } from 'react'
import {
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts'
import {
  BASELINE_ACCURACY,
  CHOSEN,
  FLOOR,
  block0HeadRecoveryRows,
  block0HeadRecoveryRuntimeRows,
  mixedSiteRows,
  mixedSiteRuntimeRows,
  sameBlockRows,
  sameBlockRuntimeRows,
  block0SameBlockRows,
  block1HeadBlock0FfnRows,
  combinationLongerRecoveryRows,
  int8ChoiceRows,
  int8ChoiceRuntimeRows,
  int8RecoveredCombinationRows,
  int8RecoveredCombinationRuntimeRows,
  int8FactoredRows,
  int8FactoredRuntimeRows,
  choiceRepeatComparisons,
  choiceRepeatRows,
  CHOICE_REPEAT_ROUNDS,
  choiceSynthesisRows,
  int8RecoveredSingleSiteRows,
  int8RecoveredSingleSiteRuntimeRows,
  lowrankChoiceRows,
  lowrankChoiceRuntimeRows,
  lowrankChoiceRecoveryRows,
  lowrankChoiceRecoveryRuntimeRows,
  lowrankChoiceLongerRecoveryRows,
  lowrankChoiceLongerRecoveryRuntimeRows,
  block0SameBlockRuntimeRows,
  block1HeadBlock0FfnRuntimeRows,
  combinationLongerRecoveryRuntimeRows,
  TRANSFORMER_BASELINE,
  TRANSFORMER_CHOSEN,
  TRANSFORMER_FLOOR,
  TRANSFORMER_INT8_CHOICE,
  TRANSFORMER_INT8_RUNTIME_CHOICE,
  TRANSFORMER_INT8_RECOVERED_CHOICE,
  TRANSFORMER_INT8_RECOVERED_RUNTIME_CHOICE,
  TRANSFORMER_INT8_SINGLE_SITE_CHOICE,
  TRANSFORMER_INT8_FACTORED_CHOICE,
  TRANSFORMER_INT8_FACTORED_RUNTIME_NUMPY_CHOICE,
  TRANSFORMER_INT8_FACTORED_RUNTIME_TORCH_CHOICE,
  TRANSFORMER_SYNTHESIS_CHOICE,
  TRANSFORMER_INT8_SINGLE_SITE_RUNTIME_CHOICE,
  TRANSFORMER_LOWRANK_CHOICE,
  TRANSFORMER_LOWRANK_RUNTIME_CHOICE,
  TRANSFORMER_LOWRANK_RECOVERY_CHOICE,
  TRANSFORMER_LOWRANK_RECOVERY_RUNTIME_CHOICE,
  TRANSFORMER_LOWRANK_LONGER_CHOICE,
  TRANSFORMER_LOWRANK_LONGER_RUNTIME_CHOICE,
  TRANSFORMER_LONGER_CHOSEN,
  frontierRows,
  gpuProbe,
  transformerGpuProbe,
  synthesisGpuProbe,
  layerPairs,
  longerRecoveryRows,
  longerRecoveryRuntimeRows,
  runtimeRows,
  transformerRows,
  transformerRuntimeRows,
  transformerSensitivityPairs,
  transformerSensitivityRuntimeRows,
} from './data'
import './index.css'

type Tab = 'frontier' | 'layers' | 'runtime' | 'gpu' | 'transformer' | 'transformer-runtime'

function formatThroughput(value: number) {
  return value.toLocaleString('en-US', { maximumFractionDigits: 1 })
}

function formatPercent(value: number) {
  return `${value > 0 ? '+' : ''}${value.toFixed(2)}%`
}

function ChoiceRepeat() {
  return (
    <div id="choice-repeat">
      <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
        A repeat run timed the same seven rows over {CHOICE_REPEAT_ROUNDS}{' '}
        rounds in a balanced order. The combined head-and-FFN prune stays
        ahead of every other candidate on both runtimes. Its float and INT8
        versions differ by less than 0.1%, so this run does not confirm a
        single choice. Differences compare the leader with each row in the
        same round, with a 95% bootstrap interval. The PyTorch interval for
        that pair just excludes zero, but a 0.07% gap is too small to matter
        in practice.
      </p>
      {choiceRepeatComparisons.map((group) => {
        const numpy = group.runtime === 'NumPy'
        return (
          <div key={group.runtime}>
            <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
              {group.runtime} leader by median: {group.leader}.
            </p>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>{group.runtime} conversion</th>
                    <th className="num">Median ex/s</th>
                    <th className="num">Range</th>
                    <th className="num">Rounds fastest</th>
                  </tr>
                </thead>
                <tbody>
                  {choiceRepeatRows.map((row) => {
                    const median = numpy ? row.numpyMedian : row.torchMedian
                    const low = numpy ? row.numpyLow : row.torchLow
                    const high = numpy ? row.numpyHigh : row.torchHigh
                    const wins = numpy ? row.numpyWins : row.torchWins
                    return (
                      <tr
                        key={row.name}
                        className={row.name === group.leader ? 'chosen' : undefined}
                      >
                        <td>{row.name}</td>
                        <td className="num">{formatThroughput(median)}</td>
                        <td className="num">
                          {formatThroughput(low)} to {formatThroughput(high)}
                        </td>
                        <td className="num">
                          {wins} of {CHOICE_REPEAT_ROUNDS}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
            <div className="table-wrap" style={{ marginTop: '1rem' }}>
              <table>
                <thead>
                  <tr>
                    <th>{group.runtime} leader against</th>
                    <th className="num">Median difference</th>
                    <th className="num">95% interval</th>
                    <th className="num">Rounds leader faster</th>
                    <th>Verdict</th>
                  </tr>
                </thead>
                <tbody>
                  {group.rows.map((row) => (
                    <tr
                      key={row.name}
                      className={row.distinguished ? undefined : 'chosen'}
                    >
                      <td>{row.name}</td>
                      <td className="num">{formatPercent(row.difference)}</td>
                      <td className="num">
                        {formatPercent(row.low)} to {formatPercent(row.high)}
                      </td>
                      <td className="num">
                        {row.wins} of {CHOICE_REPEAT_ROUNDS}
                      </td>
                      <td>{row.distinguished ? 'Leader faster' : 'Not distinguished'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )
      })}
    </div>
  )
}

function App() {
  const [tab, setTab] = useState<Tab>('frontier')
  const chosen = frontierRows.find((row) => row.chosen)
  const other = useMemo(
    () => frontierRows.filter((row) => !row.frontier && !row.chosen),
    [],
  )
  const frontier = useMemo(
    () => frontierRows.filter((row) => row.frontier && !row.chosen),
    [],
  )
  const chosenSeries = useMemo(
    () => frontierRows.filter((row) => row.chosen),
    [],
  )

  return (
    <>
      <header className="hero">
        <div className="hero-media" aria-hidden="true" />
        <div className="shell hero-content">
          <p className="brand">Neural Efficiency Frontier</p>
          <h1>How far can a network shrink before useful behavior breaks?</h1>
          <p>
            A from-scratch Fashion-MNIST lab that converts frozen copies of an
            MLP and a tiny patch transformer, times every copy, and keeps
            quality above 99% of that model's own baseline.
          </p>
          <div className="cta-row">
            <a className="cta" href="#results">
              See the measured choice
            </a>
            <a
              className="cta-ghost"
              href="#compare"
              onClick={() => setTab('runtime')}
            >
              Compare runtimes
            </a>
            <a
              className="cta-ghost"
              href="https://github.com/PeterMoschitto/Neural-Efficieny-Frontier"
            >
              View the code
            </a>
          </div>
        </div>
      </header>

      <main className="shell">
        <section id="results">
          <p className="section-kicker">Measured choices</p>
          <h2 className="section-title">Fastest network still above the floor</h2>
          <p className="section-copy">
            Both choices keep at least 99% of their own model's test accuracy.
            The MLP baseline is {BASELINE_ACCURACY} and its floor is {FLOOR}.
            MLP throughput is examples per second on one CPU thread in NumPy.
          </p>
          <div className="choice">
            <p className="section-kicker">MLP choice</p>
            <strong>{CHOSEN}</strong>
            <div className="metrics">
              <div className="metric">
                <span>Test accuracy</span>
                <b>{chosen?.accuracy.toFixed(4)}</b>
              </div>
              <div className="metric">
                <span>Median latency</span>
                <b>{chosen?.p50Ms.toFixed(3)} ms</b>
              </div>
              <div className="metric">
                <span>Throughput</span>
                <b>{formatThroughput(chosen?.throughput ?? 0)} /s</b>
              </div>
            </div>
          </div>
          <div className="choice" id="choice-repeat-summary">
            <p className="section-kicker">Transformer result</p>
            <strong>{TRANSFORMER_LONGER_CHOSEN}</strong>
            <p className="section-copy" style={{ margin: 0 }}>
              The transformer floor is {TRANSFORMER_FLOOR}. Over{' '}
              {CHOICE_REPEAT_ROUNDS} balanced rounds, the combined head-and-FFN
              prune was the fastest candidate in every round on both runtimes.
              Its float and INT8 versions differ by less than 0.1%, so the
              repeat run does not name one of them as the choice.
            </p>
            <p className="section-copy" style={{ margin: 0 }}>
              This row is the only candidate in the top group on both
              runtimes. Its INT8 version, {TRANSFORMER_SYNTHESIS_CHOICE}, was
              the choice of the earlier single timing.
            </p>
            <div className="metrics">
              <div className="metric">
                <span>Test accuracy</span>
                <b>0.8678</b>
              </div>
              <div className="metric">
                <span>NumPy median</span>
                <b>3,842.3 /s</b>
              </div>
              <div className="metric">
                <span>PyTorch median</span>
                <b>12,601.8 /s</b>
              </div>
            </div>
            <p className="section-copy" style={{ margin: '0 0 1rem' }}>
              INT8 against this float row was +0.06% on NumPy and -0.07% on
              PyTorch. The published 400-step table still chooses{' '}
              {TRANSFORMER_CHOSEN}. The repeat tables are in the Transformer
              PyTorch tab.
            </p>
          </div>

          <div className="plot-panel">
            <h3>Accuracy against throughput</h3>
            <p>
              Points farther right are faster. The dashed line is the quality
              floor. The marked point is the choice.
            </p>
            <div style={{ width: '100%', height: 360 }}>
              <ResponsiveContainer>
                <ScatterChart margin={{ top: 12, right: 18, bottom: 12, left: 8 }}>
                  <CartesianGrid stroke="rgba(19,42,36,0.12)" />
                  <XAxis
                    type="number"
                    dataKey="throughput"
                    name="Throughput"
                    unit=" /s"
                    tickFormatter={(value: number) =>
                      `${Math.round(value / 1000)}k`
                    }
                    stroke="#2f4a42"
                  />
                  <YAxis
                    type="number"
                    dataKey="accuracy"
                    name="Accuracy"
                    domain={[0.4, 0.92]}
                    stroke="#2f4a42"
                  />
                  <ZAxis range={[60, 60]} />
                  <Tooltip
                    cursor={{ strokeDasharray: '3 3' }}
                    formatter={(value, name) => {
                      const numeric = typeof value === 'number' ? value : Number(value)
                      if (name === 'throughput') {
                        return [formatThroughput(numeric), 'Throughput /s']
                      }
                      return [numeric.toFixed(4), 'Accuracy']
                    }}
                    labelFormatter={(_, payload) =>
                      payload?.[0]?.payload?.name ?? ''
                    }
                  />
                  <ReferenceLine
                    y={FLOOR}
                    stroke="#16362f"
                    strokeDasharray="5 5"
                    label={{ value: 'floor', position: 'insideTopRight', fill: '#16362f' }}
                  />
                  <Scatter name="Other" data={other} fill="#7d958a" />
                  <Scatter name="Frontier" data={frontier} fill="#1f6b4a" />
                  <Scatter name="Chosen" data={chosenSeries} fill="#b6e63a" />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>

        <section id="compare">
          <p className="section-kicker">Measured tables</p>
          <h2 className="section-title">One protocol, three questions</h2>
          <p className="section-copy">
            Theoretical counts, measured speed, and quality stay labeled
            separately. Browse the version-1 frontier, the one-layer tolerance
            table, the NumPy versus PyTorch checks, the GPU protocol status,
            the patch transformer frontier, and one-site transformer sensitivity.
          </p>
          <div className="tabs" role="tablist" aria-label="Result tables">
            {(
              [
                ['frontier', 'Frontier'],
                ['layers', 'Layer sensitivity'],
                ['runtime', 'PyTorch runtime'],
                ['gpu', 'GPU protocol'],
                ['transformer', 'Transformer'],
                ['transformer-runtime', 'Transformer PyTorch'],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                className="tab"
                role="tab"
                type="button"
                aria-selected={tab === id}
                onClick={() => setTab(id)}
              >
                {label}
              </button>
            ))}
          </div>

          {tab === 'frontier' && (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">FLOPs</th>
                    <th className="num">Bytes</th>
                    <th className="num">p50 ms</th>
                    <th className="num">Throughput /s</th>
                  </tr>
                </thead>
                <tbody>
                  {frontierRows.map((row) => (
                    <tr key={row.name} className={row.chosen ? 'chosen' : undefined}>
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{row.flops.toLocaleString('en-US')}</td>
                      <td className="num">{row.bytes.toLocaleString('en-US')}</td>
                      <td className="num">{row.p50Ms.toFixed(3)}</td>
                      <td className="num">{formatThroughput(row.throughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {tab === 'layers' && (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Layer</th>
                    <th>Method</th>
                    <th className="num">Fraction</th>
                    <th className="num">Plain</th>
                    <th className="num">Recovered</th>
                    <th>Label</th>
                  </tr>
                </thead>
                <tbody>
                  {layerPairs.map((row) => (
                    <tr key={`${row.layer}-${row.method}-${row.fraction}`}>
                      <td>{row.layer}</td>
                      <td>{row.method}</td>
                      <td className="num">{row.fraction}</td>
                      <td className="num">{row.plain.toFixed(4)}</td>
                      <td className="num">{row.recovered.toFixed(4)}</td>
                      <td>
                        <span className={`label ${row.label}`}>{row.label}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {tab === 'runtime' && (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">NumPy /s</th>
                    <th className="num">PyTorch /s</th>
                  </tr>
                </thead>
                <tbody>
                  {runtimeRows.map((row) => (
                    <tr
                      key={row.name}
                      className={row.name === CHOSEN ? 'chosen' : undefined}
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {tab === 'transformer' && (
            <>
              <p className="section-copy" style={{ marginBottom: '1rem' }}>
                Patch transformer baseline {TRANSFORMER_BASELINE}. Floor{' '}
                {TRANSFORMER_FLOOR}. Choice under the floor:{' '}
                {TRANSFORMER_CHOSEN}. Combining head prune with FFN prune 30%
                is faster after recovery and still misses the floor.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">FLOPs</th>
                    <th className="num">Bytes</th>
                    <th className="num">p50 ms</th>
                    <th className="num">Throughput /s</th>
                  </tr>
                </thead>
                <tbody>
                  {transformerRows.map((row) => (
                    <tr
                      key={row.name}
                      className={row.chosen ? 'chosen' : undefined}
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{row.flops.toLocaleString('en-US')}</td>
                      <td className="num">{row.bytes.toLocaleString('en-US')}</td>
                      <td className="num">{row.p50Ms.toFixed(3)}</td>
                      <td className="num">{formatThroughput(row.throughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                A separate 800-step run recovered the two rows that stopped at
                0.8626. Both cleared {TRANSFORMER_FLOOR}. The fastest row in
                that run is {TRANSFORMER_LONGER_CHOSEN}. The 400-step table
                above is unchanged.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">FLOPs</th>
                    <th className="num">Bytes</th>
                    <th className="num">p50 ms</th>
                    <th className="num">Throughput /s</th>
                  </tr>
                </thead>
                <tbody>
                  {longerRecoveryRows.map((row) => (
                    <tr
                      key={row.name}
                      className={row.chosen ? 'chosen' : undefined}
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{row.flops.toLocaleString('en-US')}</td>
                      <td className="num">{row.bytes.toLocaleString('en-US')}</td>
                      <td className="num">{row.p50Ms.toFixed(3)}</td>
                      <td className="num">{formatThroughput(row.throughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                A separate run changed one site at a time. Block 1 can lose 30%
                of its FFN and still clear {TRANSFORMER_FLOOR} with no recovery.
                Block 0 needs recovery for that same cut. Dropping one head in
                block 0 recovers to 0.8644 and still misses the floor. These
                rows do not replace the 400-step choice above.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Site</th>
                    <th>Cut</th>
                    <th className="num">Plain</th>
                    <th className="num">Recovered</th>
                    <th className="num">Recovered /s</th>
                    <th>Label</th>
                  </tr>
                </thead>
                <tbody>
                  {transformerSensitivityPairs.map((row) => (
                    <tr key={`${row.site}-${row.cut}`}>
                      <td>{row.site}</td>
                      <td>{row.cut}</td>
                      <td className="num">{row.plain.toFixed(4)}</td>
                      <td className="num">{row.recovered.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.throughput)}</td>
                      <td>
                        <span className={`label ${row.label}`}>{row.label}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                A separate 800-step run recovered the block-0 head miss that
                stopped at 0.8644. The 800-step row scored 0.8716 and cleared{' '}
                {TRANSFORMER_FLOOR}. It stayed slower than ffn prune 30% plus
                recovery in that run, so this table still chooses{' '}
                {TRANSFORMER_CHOSEN}. The 400-step sensitivity label is
                unchanged.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">FLOPs</th>
                    <th className="num">Bytes</th>
                    <th className="num">p50 ms</th>
                    <th className="num">Throughput /s</th>
                  </tr>
                </thead>
                <tbody>
                  {block0HeadRecoveryRows.map((row) => (
                    <tr
                      key={row.name}
                      className={row.chosen ? 'chosen' : undefined}
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{row.flops.toLocaleString('en-US')}</td>
                      <td className="num">{row.bytes.toLocaleString('en-US')}</td>
                      <td className="num">{row.p50Ms.toFixed(3)}</td>
                      <td className="num">{formatThroughput(row.throughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                A separate run combined the block-0 head drop with a 30% prune
                of the block-1 FFN. After 400 recovery steps the combination
                scored 0.8663 and cleared {TRANSFORMER_FLOOR}. It stayed slower
                than ffn prune 30% plus recovery in that run, so this table
                still chooses {TRANSFORMER_CHOSEN}.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">FLOPs</th>
                    <th className="num">Bytes</th>
                    <th className="num">p50 ms</th>
                    <th className="num">Throughput /s</th>
                  </tr>
                </thead>
                <tbody>
                  {mixedSiteRows.map((row) => (
                    <tr
                      key={row.name}
                      className={row.chosen ? 'chosen' : undefined}
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{row.flops.toLocaleString('en-US')}</td>
                      <td className="num">{row.bytes.toLocaleString('en-US')}</td>
                      <td className="num">{row.p50Ms.toFixed(3)}</td>
                      <td className="num">{formatThroughput(row.throughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                A separate run combined the block-1 head drop with a 30% prune
                of the block-1 FFN. After 400 recovery steps the combination
                scored 0.8692 and cleared {TRANSFORMER_FLOOR}. It stayed slower
                than ffn prune 30% plus recovery in that run, so this table
                still chooses {TRANSFORMER_CHOSEN}.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">FLOPs</th>
                    <th className="num">Bytes</th>
                    <th className="num">p50 ms</th>
                    <th className="num">Throughput /s</th>
                  </tr>
                </thead>
                <tbody>
                  {sameBlockRows.map((row) => (
                    <tr
                      key={row.name}
                      className={row.chosen ? 'chosen' : undefined}
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{row.flops.toLocaleString('en-US')}</td>
                      <td className="num">{row.bytes.toLocaleString('en-US')}</td>
                      <td className="num">{row.p50Ms.toFixed(3)}</td>
                      <td className="num">{formatThroughput(row.throughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                A separate run combined the block-0 head drop with a 30% prune
                of the block-0 FFN. After 400 recovery steps the combination
                scored 0.8648 and still missed {TRANSFORMER_FLOOR}. This table
                still chooses {TRANSFORMER_CHOSEN}.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">FLOPs</th>
                    <th className="num">Bytes</th>
                    <th className="num">p50 ms</th>
                    <th className="num">Throughput /s</th>
                  </tr>
                </thead>
                <tbody>
                  {block0SameBlockRows.map((row) => (
                    <tr
                      key={row.name}
                      className={row.chosen ? 'chosen' : undefined}
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{row.flops.toLocaleString('en-US')}</td>
                      <td className="num">{row.bytes.toLocaleString('en-US')}</td>
                      <td className="num">{row.p50Ms.toFixed(3)}</td>
                      <td className="num">{formatThroughput(row.throughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                A separate run combined the block-1 head drop with a 30% prune
                of the block-0 FFN. After 400 recovery steps the combination
                scored 0.8642 and still missed {TRANSFORMER_FLOOR}. This table
                still chooses {TRANSFORMER_CHOSEN}.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">FLOPs</th>
                    <th className="num">Bytes</th>
                    <th className="num">p50 ms</th>
                    <th className="num">Throughput /s</th>
                  </tr>
                </thead>
                <tbody>
                  {block1HeadBlock0FfnRows.map((row) => (
                    <tr
                      key={row.name}
                      className={row.chosen ? 'chosen' : undefined}
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{row.flops.toLocaleString('en-US')}</td>
                      <td className="num">{row.bytes.toLocaleString('en-US')}</td>
                      <td className="num">{row.p50Ms.toFixed(3)}</td>
                      <td className="num">{formatThroughput(row.throughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                A separate 800-step run recovered the two combination misses
                that stopped at 0.8648 and 0.8642. Both 800-step rows cleared{' '}
                {TRANSFORMER_FLOOR}. They stayed slower than ffn prune 30% plus
                recovery in that run, so this table still chooses{' '}
                {TRANSFORMER_CHOSEN}. The 400-step combination tables are
                unchanged.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">FLOPs</th>
                    <th className="num">Bytes</th>
                    <th className="num">p50 ms</th>
                    <th className="num">Throughput /s</th>
                  </tr>
                </thead>
                <tbody>
                  {combinationLongerRecoveryRows.map((row) => (
                    <tr
                      key={row.name}
                      className={row.chosen ? 'chosen' : undefined}
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{row.flops.toLocaleString('en-US')}</td>
                      <td className="num">{row.bytes.toLocaleString('en-US')}</td>
                      <td className="num">{row.p50Ms.toFixed(3)}</td>
                      <td className="num">{formatThroughput(row.throughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                A separate run quantized the floor choice itself. Both INT8
                paths cleared {TRANSFORMER_FLOOR} at 0.8691. Scaled INT8 stored
                88,224 bytes and measured 3,579.0/s, faster than the same-run
                float choice at 3,417.8/s. This table chooses{' '}
                {TRANSFORMER_INT8_CHOICE}. The published transformer table
                above still chooses {TRANSFORMER_CHOSEN}.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">FLOPs</th>
                    <th className="num">Bytes</th>
                    <th className="num">p50 ms</th>
                    <th className="num">Throughput /s</th>
                  </tr>
                </thead>
                <tbody>
                  {int8ChoiceRows.map((row) => (
                    <tr
                      key={row.name}
                      className={row.chosen ? 'chosen' : undefined}
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{row.flops.toLocaleString('en-US')}</td>
                      <td className="num">{row.bytes.toLocaleString('en-US')}</td>
                      <td className="num">{row.p50Ms.toFixed(3)}</td>
                      <td className="num">{formatThroughput(row.throughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                A later run quantized the other recovered head-and-FFN
                combinations that already clear {TRANSFORMER_FLOOR}. Both INT8
                paths of every combination cleared the floor. This NumPy run
                chooses {TRANSFORMER_INT8_RECOVERED_CHOICE} at 0.8685 and
                3,831.0/s, faster than the same-run float reference at
                3,767.9/s. Scaled INT8 of that net stored 78,496 bytes and
                measured 3,735.0/s. The dual-kernel re-time keeps that dequant
                choice on both kernels. The published transformer table still
                chooses {TRANSFORMER_CHOSEN}.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">FLOPs</th>
                    <th className="num">Bytes</th>
                    <th className="num">p50 ms</th>
                    <th className="num">Throughput /s</th>
                  </tr>
                </thead>
                <tbody>
                  {int8RecoveredCombinationRows.map((row) => (
                    <tr
                      key={row.name}
                      className={row.chosen ? 'chosen' : undefined}
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{row.flops.toLocaleString('en-US')}</td>
                      <td className="num">{row.bytes.toLocaleString('en-US')}</td>
                      <td className="num">{row.p50Ms.toFixed(3)}</td>
                      <td className="num">{formatThroughput(row.throughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                A later run quantized the recovered single-site rows that
                already clear {TRANSFORMER_FLOOR}, plus the two 800-step head
                recoveries that first cleared a miss. Both INT8 paths of every
                recovered net cleared the floor. Every quantized row stayed
                slower than the same-run float recovered prune. This NumPy run
                chooses {TRANSFORMER_INT8_SINGLE_SITE_CHOICE} at 0.8688 and
                3,756.4/s. The fastest quantized row was int8 of block 0 ffn
                prune 30% + recover at 0.8689 and 3,308.4/s. The published
                transformer table still chooses {TRANSFORMER_CHOSEN}.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">FLOPs</th>
                    <th className="num">Bytes</th>
                    <th className="num">p50 ms</th>
                    <th className="num">Throughput /s</th>
                  </tr>
                </thead>
                <tbody>
                  {int8RecoveredSingleSiteRows.map((row) => (
                    <tr
                      key={row.name}
                      className={row.chosen ? 'chosen' : undefined}
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{row.flops.toLocaleString('en-US')}</td>
                      <td className="num">{row.bytes.toLocaleString('en-US')}</td>
                      <td className="num">{row.p50Ms.toFixed(3)}</td>
                      <td className="num">{formatThroughput(row.throughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                A later run quantized the recovered factored nets that already
                clear {TRANSFORMER_FLOOR}. Each thin factor was quantized, and
                the dequant path kept the four FFN maps. Both INT8 paths of
                every factored net cleared the floor. This NumPy run chooses{' '}
                {TRANSFORMER_INT8_FACTORED_CHOICE} at 0.8678 and 3,756.6/s,
                faster than the same-run float recovered prune at 3,745.2/s.
                Scaled INT8 of that net stored 76,064 bytes and measured
                3,603.3/s. The published transformer table still chooses{' '}
                {TRANSFORMER_CHOSEN}.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">FLOPs</th>
                    <th className="num">Bytes</th>
                    <th className="num">p50 ms</th>
                    <th className="num">Throughput /s</th>
                  </tr>
                </thead>
                <tbody>
                  {int8FactoredRows.map((row) => (
                    <tr
                      key={row.name}
                      className={row.chosen ? 'chosen' : undefined}
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{row.flops.toLocaleString('en-US')}</td>
                      <td className="num">{row.bytes.toLocaleString('en-US')}</td>
                      <td className="num">{row.p50Ms.toFixed(3)}</td>
                      <td className="num">{formatThroughput(row.throughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                The INT8 factored rows were timed again under NumPy and
                PyTorch. Both INT8 paths of every factored net cleared{' '}
                {TRANSFORMER_FLOOR}. The two runtimes choose different rows.
                NumPy picks {TRANSFORMER_INT8_FACTORED_RUNTIME_NUMPY_CHOICE} at
                0.8683 and 3,779.6/s. PyTorch picks{' '}
                {TRANSFORMER_INT8_FACTORED_RUNTIME_TORCH_CHOICE} at 0.8678 and
                11,664.2/s. Those two rows are 0.2/s apart on NumPy and 0.6/s
                apart on PyTorch. Both stay faster than the same-run float
                recovered prune on both kernels. The published transformer
                table still chooses {TRANSFORMER_CHOSEN}.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">NumPy /s</th>
                    <th className="num">PyTorch /s</th>
                  </tr>
                </thead>
                <tbody>
                  {int8FactoredRuntimeRows.map((row) => (
                    <tr
                      key={row.name}
                      className={
                        row.name === TRANSFORMER_INT8_FACTORED_RUNTIME_NUMPY_CHOICE ||
                        row.name === TRANSFORMER_INT8_FACTORED_RUNTIME_TORCH_CHOICE
                          ? 'chosen'
                          : undefined
                      }
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                A separate run timed the published transformer choice and the
                later rows that already beat it on both kernels. In that
                single timing both runtimes chose{' '}
                {TRANSFORMER_SYNTHESIS_CHOICE}, accuracy 0.8685, at 3,844.0/s
                on NumPy and 12,970.5/s on PyTorch. The published transformer
                table still chooses {TRANSFORMER_CHOSEN}. The repeat timing
                is in the Transformer PyTorch tab.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Conversion</th>
                    <th className="num">Test accuracy</th>
                    <th className="num">FLOPs / image</th>
                    <th className="num">Stored bytes</th>
                    <th className="num">NumPy ex/s</th>
                    <th className="num">PyTorch ex/s</th>
                  </tr>
                </thead>
                <tbody>
                  {choiceSynthesisRows.map((row) => (
                    <tr
                      key={row.name}
                      className={
                        row.name === TRANSFORMER_SYNTHESIS_CHOICE
                          ? 'chosen'
                          : undefined
                      }
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{row.flops.toLocaleString('en-US')}</td>
                      <td className="num">{row.bytes.toLocaleString('en-US')}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                A separate run applied explicit FFN factors to the floor
                choice. Low-rank 0.5 scored 0.8614 and low-rank 0.25 scored
                0.8137, so both miss {TRANSFORMER_FLOOR}. Both were faster
                than the same-run float choice at 3,164.8/s. Without
                post-factor recovery this table keeps choosing{' '}
                {TRANSFORMER_LOWRANK_CHOICE}. The published transformer table
                above still chooses {TRANSFORMER_CHOSEN}.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">FLOPs</th>
                    <th className="num">Bytes</th>
                    <th className="num">p50 ms</th>
                    <th className="num">Throughput /s</th>
                  </tr>
                </thead>
                <tbody>
                  {lowrankChoiceRows.map((row) => (
                    <tr
                      key={row.name}
                      className={row.chosen ? 'chosen' : undefined}
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{row.flops.toLocaleString('en-US')}</td>
                      <td className="num">{row.bytes.toLocaleString('en-US')}</td>
                      <td className="num">{row.p50Ms.toFixed(3)}</td>
                      <td className="num">{formatThroughput(row.throughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                A second 400-step recovery ran on those factored nets. Low-rank
                0.5 rose to 0.8630 and low-rank 0.25 to 0.8639, so both still
                miss {TRANSFORMER_FLOOR}. This table keeps choosing{' '}
                {TRANSFORMER_LOWRANK_RECOVERY_CHOICE}. The published transformer
                table above still chooses {TRANSFORMER_CHOSEN}.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">FLOPs</th>
                    <th className="num">Bytes</th>
                    <th className="num">p50 ms</th>
                    <th className="num">Throughput /s</th>
                  </tr>
                </thead>
                <tbody>
                  {lowrankChoiceRecoveryRows.map((row) => (
                    <tr
                      key={row.name}
                      className={row.chosen ? 'chosen' : undefined}
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{row.flops.toLocaleString('en-US')}</td>
                      <td className="num">{row.bytes.toLocaleString('en-US')}</td>
                      <td className="num">{row.p50Ms.toFixed(3)}</td>
                      <td className="num">{formatThroughput(row.throughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                An 800-step recovery ran on those factored nets, starting from
                the factored weights. Low-rank 0.5 rose to 0.8743 and stayed
                slower than the float choice. Low-rank 0.25 rose to 0.8683 at
                3,747.7 examples per second and cleared {TRANSFORMER_FLOOR}.
                This NumPy table chooses {TRANSFORMER_LOWRANK_LONGER_CHOICE}.
                The published transformer table above still chooses{' '}
                {TRANSFORMER_CHOSEN}.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">FLOPs</th>
                    <th className="num">Bytes</th>
                    <th className="num">p50 ms</th>
                    <th className="num">Throughput /s</th>
                  </tr>
                </thead>
                <tbody>
                  {lowrankChoiceLongerRecoveryRows.map((row) => (
                    <tr
                      key={row.name}
                      className={row.chosen ? 'chosen' : undefined}
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{row.flops.toLocaleString('en-US')}</td>
                      <td className="num">{row.bytes.toLocaleString('en-US')}</td>
                      <td className="num">{row.p50Ms.toFixed(3)}</td>
                      <td className="num">{formatThroughput(row.throughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
            </>
          )}

          {tab === 'transformer-runtime' && (
            <>
              <p className="section-copy" style={{ marginBottom: '1rem' }}>
                Same transformer grid, including the head-prune plus FFN-prune
                rows, timed again under PyTorch on CPU. Both runtimes pick{' '}
                {TRANSFORMER_CHOSEN}. Dropping two heads and pruning 30% of the
                FFN is the fastest PyTorch row and still misses the 0.8657
                floor at 0.5174.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">NumPy /s</th>
                    <th className="num">PyTorch /s</th>
                  </tr>
                </thead>
                <tbody>
                  {transformerRuntimeRows.map((row) => (
                    <tr
                      key={row.name}
                      className={
                        row.name === TRANSFORMER_CHOSEN ? 'chosen' : undefined
                      }
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                The six 800-step rows, timed again under PyTorch. Both runtimes
                pick {TRANSFORMER_LONGER_CHOSEN}. The 400-step table above still
                chooses {TRANSFORMER_CHOSEN}.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">NumPy /s</th>
                    <th className="num">PyTorch /s</th>
                  </tr>
                </thead>
                <tbody>
                  {longerRecoveryRuntimeRows.map((row) => (
                    <tr
                      key={row.name}
                      className={
                        row.name === TRANSFORMER_LONGER_CHOSEN
                          ? 'chosen'
                          : undefined
                      }
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                The 17 one-site sensitivity rows, timed again under PyTorch.
                NumPy and PyTorch assign the same labels. Block 1 FFN prune 30%
                stays high, block 0 FFN prune 30% stays medium, and block 0
                head prune 1 stays low after recovery to 0.8644. These labels
                do not replace {TRANSFORMER_CHOSEN}.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">NumPy /s</th>
                    <th className="num">PyTorch /s</th>
                    <th>NumPy label</th>
                    <th>PyTorch label</th>
                  </tr>
                </thead>
                <tbody>
                  {transformerSensitivityRuntimeRows.map((row) => (
                    <tr key={row.name}>
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                      <td>
                        {row.numpyLabel ? (
                          <span className={`label ${row.numpyLabel}`}>{row.numpyLabel}</span>
                        ) : null}
                      </td>
                      <td>
                        {row.torchLabel ? (
                          <span className={`label ${row.torchLabel}`}>{row.torchLabel}</span>
                        ) : null}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                The four block-0 head recovery rows, timed again under PyTorch.
                Both runtimes pick {TRANSFORMER_CHOSEN}. The 800-step block-0
                row scored 0.8716 and cleared {TRANSFORMER_FLOOR}. It stayed
                slower than that choice on both kernels. The 400-step block-0
                row still misses the floor at 0.8644.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">NumPy /s</th>
                    <th className="num">PyTorch /s</th>
                  </tr>
                </thead>
                <tbody>
                  {block0HeadRecoveryRuntimeRows.map((row) => (
                    <tr
                      key={row.name}
                      className={
                        row.name === TRANSFORMER_CHOSEN ? 'chosen' : undefined
                      }
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                The six mixed-site rows, timed again under PyTorch. Both
                runtimes pick {TRANSFORMER_CHOSEN}. The recovered combination
                scored 0.8663 and cleared {TRANSFORMER_FLOOR}. It stayed slower
                than that choice on both kernels.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">NumPy /s</th>
                    <th className="num">PyTorch /s</th>
                  </tr>
                </thead>
                <tbody>
                  {mixedSiteRuntimeRows.map((row) => (
                    <tr
                      key={row.name}
                      className={
                        row.name === TRANSFORMER_CHOSEN ? 'chosen' : undefined
                      }
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                The six same-block rows, timed again under PyTorch. Both
                runtimes pick {TRANSFORMER_CHOSEN}. The recovered combination
                scored 0.8692 and cleared {TRANSFORMER_FLOOR}. It stayed slower
                than that choice on both kernels.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">NumPy /s</th>
                    <th className="num">PyTorch /s</th>
                  </tr>
                </thead>
                <tbody>
                  {sameBlockRuntimeRows.map((row) => (
                    <tr
                      key={row.name}
                      className={
                        row.name === TRANSFORMER_CHOSEN ? 'chosen' : undefined
                      }
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                The six block-0 same-block rows, timed again under PyTorch. Both
                runtimes pick {TRANSFORMER_CHOSEN}. The recovered combination
                scored 0.8648 and still missed {TRANSFORMER_FLOOR}.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">NumPy /s</th>
                    <th className="num">PyTorch /s</th>
                  </tr>
                </thead>
                <tbody>
                  {block0SameBlockRuntimeRows.map((row) => (
                    <tr
                      key={row.name}
                      className={
                        row.name === TRANSFORMER_CHOSEN ? 'chosen' : undefined
                      }
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                The six remaining mixed-site rows, timed again under PyTorch. Both
                runtimes pick {TRANSFORMER_CHOSEN}. The recovered combination
                scored 0.8642 and still missed {TRANSFORMER_FLOOR}.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">NumPy /s</th>
                    <th className="num">PyTorch /s</th>
                  </tr>
                </thead>
                <tbody>
                  {block1HeadBlock0FfnRuntimeRows.map((row) => (
                    <tr
                      key={row.name}
                      className={
                        row.name === TRANSFORMER_CHOSEN ? 'chosen' : undefined
                      }
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                The six combination longer-recovery rows, timed again under
                PyTorch. Both runtimes pick {TRANSFORMER_CHOSEN}. Both 800-step
                rows cleared {TRANSFORMER_FLOOR} and stayed slower than that
                choice.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">NumPy /s</th>
                    <th className="num">PyTorch /s</th>
                  </tr>
                </thead>
                <tbody>
                  {combinationLongerRecoveryRuntimeRows.map((row) => (
                    <tr
                      key={row.name}
                      className={
                        row.name === TRANSFORMER_CHOSEN ? 'chosen' : undefined
                      }
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                The INT8-of-choice rows were timed again under NumPy and
                PyTorch. Both INT8 paths cleared {TRANSFORMER_FLOOR} at 0.8691.
                Both runtimes pick {TRANSFORMER_INT8_RUNTIME_CHOICE}. Scaled
                INT8 stayed slower than the float choice on both kernels. The
                NumPy-only note still records a scaled win.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">NumPy /s</th>
                    <th className="num">PyTorch /s</th>
                  </tr>
                </thead>
                <tbody>
                  {int8ChoiceRuntimeRows.map((row) => (
                    <tr
                      key={row.name}
                      className={
                        row.name === TRANSFORMER_INT8_RUNTIME_CHOICE
                          ? 'chosen'
                          : undefined
                      }
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                The low-rank-of-choice rows were timed again under NumPy and
                PyTorch. Both factor fractions still miss {TRANSFORMER_FLOOR}.
                Both runtimes pick {TRANSFORMER_LOWRANK_RUNTIME_CHOICE}. The
                NumPy-only note&apos;s low-rank speed win did not survive this
                re-time.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">NumPy /s</th>
                    <th className="num">PyTorch /s</th>
                  </tr>
                </thead>
                <tbody>
                  {lowrankChoiceRuntimeRows.map((row) => (
                    <tr
                      key={row.name}
                      className={
                        row.name === TRANSFORMER_LOWRANK_RUNTIME_CHOICE
                          ? 'chosen'
                          : undefined
                      }
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                The post-factor recovery rows were timed again under NumPy and
                PyTorch. Both recovered factor rows still miss{' '}
                {TRANSFORMER_FLOOR} at 0.8630 and 0.8639. Both runtimes pick{' '}
                {TRANSFORMER_LOWRANK_RECOVERY_RUNTIME_CHOICE}. The recovered
                0.25 row was faster than the float choice on both kernels and
                still missed.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">NumPy /s</th>
                    <th className="num">PyTorch /s</th>
                  </tr>
                </thead>
                <tbody>
                  {lowrankChoiceRecoveryRuntimeRows.map((row) => (
                    <tr
                      key={row.name}
                      className={
                        row.name === TRANSFORMER_LOWRANK_RECOVERY_RUNTIME_CHOICE
                          ? 'chosen'
                          : undefined
                      }
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                The 800-step post-factor recovery rows were timed again under
                NumPy and PyTorch. Both 800-step factored rows still clear{' '}
                {TRANSFORMER_FLOOR} at 0.8743 and 0.8683. Both stay slower than
                the float choice on both kernels. Both runtimes pick{' '}
                {TRANSFORMER_LOWRANK_LONGER_RUNTIME_CHOICE}. The NumPy-only
                speed win did not survive this re-time.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">NumPy /s</th>
                    <th className="num">PyTorch /s</th>
                  </tr>
                </thead>
                <tbody>
                  {lowrankChoiceLongerRecoveryRuntimeRows.map((row) => (
                    <tr
                      key={row.name}
                      className={
                        row.name === TRANSFORMER_LOWRANK_LONGER_RUNTIME_CHOICE
                          ? 'chosen'
                          : undefined
                      }
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                The INT8 recovered-combination rows were timed again under
                NumPy and PyTorch. Both runtimes pick{' '}
                {TRANSFORMER_INT8_RECOVERED_RUNTIME_CHOICE} at 0.8685. That row
                stays faster than the same-run float recovered prune on both
                kernels. Scaled INT8 of that net stored 78,496 bytes. The
                kernels disagree on whether scaled INT8 is faster than the
                float reference.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">NumPy /s</th>
                    <th className="num">PyTorch /s</th>
                  </tr>
                </thead>
                <tbody>
                  {int8RecoveredCombinationRuntimeRows.map((row) => (
                    <tr
                      key={row.name}
                      className={
                        row.name === TRANSFORMER_INT8_RECOVERED_RUNTIME_CHOICE
                          ? 'chosen'
                          : undefined
                      }
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                The INT8 recovered single-site rows were timed again under
                NumPy and PyTorch. Both runtimes pick{' '}
                {TRANSFORMER_INT8_SINGLE_SITE_RUNTIME_CHOICE} at 0.8688.
                NumPy measured 3,754.2/s and PyTorch measured 11,262.3/s.
                Every quantized row cleared {TRANSFORMER_FLOOR} and stayed
                slower than that float reference on both kernels.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">NumPy /s</th>
                    <th className="num">PyTorch /s</th>
                  </tr>
                </thead>
                <tbody>
                  {int8RecoveredSingleSiteRuntimeRows.map((row) => (
                    <tr
                      key={row.name}
                      className={
                        row.name === TRANSFORMER_INT8_SINGLE_SITE_RUNTIME_CHOICE
                          ? 'chosen'
                          : undefined
                      }
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                The INT8 factored rows were timed again under NumPy and
                PyTorch. Both INT8 paths of every factored net cleared{' '}
                {TRANSFORMER_FLOOR}. The two runtimes choose different rows.
                NumPy picks {TRANSFORMER_INT8_FACTORED_RUNTIME_NUMPY_CHOICE} at
                0.8683 and 3,779.6/s. PyTorch picks{' '}
                {TRANSFORMER_INT8_FACTORED_RUNTIME_TORCH_CHOICE} at 0.8678 and
                11,664.2/s. Those two rows are 0.2/s apart on NumPy and 0.6/s
                apart on PyTorch. Both stay faster than the same-run float
                recovered prune on both kernels. The published transformer
                table still chooses {TRANSFORMER_CHOSEN}.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Config</th>
                    <th className="num">Accuracy</th>
                    <th className="num">NumPy /s</th>
                    <th className="num">PyTorch /s</th>
                  </tr>
                </thead>
                <tbody>
                  {int8FactoredRuntimeRows.map((row) => (
                    <tr
                      key={`runtime-${row.name}`}
                      className={
                        row.name === TRANSFORMER_INT8_FACTORED_RUNTIME_NUMPY_CHOICE ||
                        row.name === TRANSFORMER_INT8_FACTORED_RUNTIME_TORCH_CHOICE
                          ? 'chosen'
                          : undefined
                      }
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <p className="section-copy" style={{ margin: '1.5rem 0 1rem' }}>
                A separate run timed the published transformer choice and the
                later rows that already beat it on both kernels. In that
                single timing both runtimes chose{' '}
                {TRANSFORMER_SYNTHESIS_CHOICE}, accuracy 0.8685, at 3,844.0/s
                on NumPy and 12,970.5/s on PyTorch. The published transformer
                table still chooses {TRANSFORMER_CHOSEN}. The repeat timing
                below compares these rows over several rounds.
              </p>
              <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Conversion</th>
                    <th className="num">Test accuracy</th>
                    <th className="num">FLOPs / image</th>
                    <th className="num">Stored bytes</th>
                    <th className="num">NumPy ex/s</th>
                    <th className="num">PyTorch ex/s</th>
                  </tr>
                </thead>
                <tbody>
                  {choiceSynthesisRows.map((row) => (
                    <tr
                      key={row.name}
                      className={
                        row.name === TRANSFORMER_SYNTHESIS_CHOICE
                          ? 'chosen'
                          : undefined
                      }
                    >
                      <td>{row.name}</td>
                      <td className="num">{row.accuracy.toFixed(4)}</td>
                      <td className="num">{row.flops.toLocaleString('en-US')}</td>
                      <td className="num">{row.bytes.toLocaleString('en-US')}</td>
                      <td className="num">{formatThroughput(row.numpyThroughput)}</td>
                      <td className="num">{formatThroughput(row.torchThroughput)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
              <ChoiceRepeat />
              <div className="gpu-status" id="transformer-gpu" style={{ marginTop: '1.5rem' }}>
                <p>
                  The transformer GPU protocol times the same published
                  transformer grid with CUDA events, peak allocated VRAM, and
                  NVML utilization and energy when those samples exist. This
                  published probe is from the cloud host that built the app.
                </p>
                <dl className="probe-grid">
                  <div>
                    <dt>CUDA</dt>
                    <dd>{transformerGpuProbe.cudaAvailable ? 'yes' : 'no'}</dd>
                  </div>
                  <div>
                    <dt>Device</dt>
                    <dd>{transformerGpuProbe.deviceName ?? 'none'}</dd>
                  </div>
                  <div>
                    <dt>Torch / CUDA build</dt>
                    <dd>
                      {transformerGpuProbe.torchVersion}
                      {transformerGpuProbe.cudaBuild
                        ? ` / ${transformerGpuProbe.cudaBuild}`
                        : ''}
                    </dd>
                  </div>
                  <div>
                    <dt>NVML</dt>
                    <dd>
                      {transformerGpuProbe.nvmlAvailable ? 'yes' : 'no'}
                      {transformerGpuProbe.nvmlDetail
                        ? ` — ${transformerGpuProbe.nvmlDetail}`
                        : ''}
                    </dd>
                  </div>
                  <div>
                    <dt>Measured table</dt>
                    <dd>
                      {transformerGpuProbe.measured
                        ? 'yes'
                        : 'no — status note only'}
                    </dd>
                  </div>
                </dl>
                {!transformerGpuProbe.measured && (
                  <p className="probe-hint">
                    Re-run{' '}
                    <code>python -m nef.transformer.gpu --publish docs/report</code>{' '}
                    on a machine with a CUDA device to replace this status note
                    with a timing table.
                  </p>
                )}
              </div>
              <div className="gpu-status" id="synthesis-gpu">
                <p>
                  The synthesis GPU protocol times the seven synthesis rows,
                  including {TRANSFORMER_SYNTHESIS_CHOICE}, with CUDA events,
                  peak allocated VRAM, and NVML utilization and energy when
                  those samples exist. This published probe is from the cloud
                  host that built the app.
                </p>
                <dl className="probe-grid">
                  <div>
                    <dt>CUDA</dt>
                    <dd>{synthesisGpuProbe.cudaAvailable ? 'yes' : 'no'}</dd>
                  </div>
                  <div>
                    <dt>Device</dt>
                    <dd>{synthesisGpuProbe.deviceName ?? 'none'}</dd>
                  </div>
                  <div>
                    <dt>Torch / CUDA build</dt>
                    <dd>
                      {synthesisGpuProbe.torchVersion}
                      {synthesisGpuProbe.cudaBuild
                        ? ` / ${synthesisGpuProbe.cudaBuild}`
                        : ''}
                    </dd>
                  </div>
                  <div>
                    <dt>NVML</dt>
                    <dd>
                      {synthesisGpuProbe.nvmlAvailable ? 'yes' : 'no'}
                      {synthesisGpuProbe.nvmlDetail
                        ? ` — ${synthesisGpuProbe.nvmlDetail}`
                        : ''}
                    </dd>
                  </div>
                  <div>
                    <dt>Measured table</dt>
                    <dd>
                      {synthesisGpuProbe.measured
                        ? 'yes'
                        : 'no — status note only'}
                    </dd>
                  </div>
                </dl>
                {!synthesisGpuProbe.measured && (
                  <p className="probe-hint">
                    Re-run{' '}
                    <code>
                      python -m nef.transformer.choice_synthesis_gpu --publish
                      docs/report
                    </code>{' '}
                    on a machine with a CUDA device to replace this status note
                    with a timing table.
                  </p>
                )}
              </div>
            </>
          )}

          {tab === 'gpu' && (
            <div className="gpu-status" id="gpu">
              <p>
                The GPU protocol times the same conversion grid with CUDA
                events, peak allocated VRAM, and NVML utilization and energy
                when those samples exist. This published probe is from the
                cloud host that built the app.
              </p>
              <dl className="probe-grid">
                <div>
                  <dt>CUDA available</dt>
                  <dd>{gpuProbe.cudaAvailable ? 'yes' : 'no'}</dd>
                </div>
                <div>
                  <dt>Device</dt>
                  <dd>{gpuProbe.deviceName ?? 'none'}</dd>
                </div>
                <div>
                  <dt>Torch / CUDA build</dt>
                  <dd>
                    {gpuProbe.torchVersion}
                    {gpuProbe.cudaBuild ? ` / ${gpuProbe.cudaBuild}` : ''}
                  </dd>
                </div>
                <div>
                  <dt>NVML</dt>
                  <dd>
                    {gpuProbe.nvmlAvailable ? 'yes' : 'no'}
                    {gpuProbe.nvmlDetail ? ` — ${gpuProbe.nvmlDetail}` : ''}
                  </dd>
                </div>
                <div>
                  <dt>Measured table</dt>
                  <dd>
                    {gpuProbe.measured
                      ? 'published'
                      : 'not yet — no timings invented'}
                  </dd>
                </div>
              </dl>
              {!gpuProbe.measured && (
                <p className="footnote">
                  Re-run <code>python -m nef.gpu --publish docs/report</code> on
                  a machine where <code>torch.cuda.is_available()</code> is true
                  to fill this tab with p50, throughput, VRAM, and energy. The
                  transformer synthesis rows use{' '}
                  <code>python -m nef.transformer.choice_synthesis_gpu</code>.
                </p>
              )}
            </div>
          )}
        </section>

        <section>
          <p className="section-kicker">What held</p>
          <h2 className="section-title">Findings from the measured runs</h2>
          <div className="findings">
            <article className="finding">
              <h3>The repeated timing narrows the transformer choice</h3>
              <p>
                Over {CHOICE_REPEAT_ROUNDS} rounds in a balanced order,{' '}
                {TRANSFORMER_LONGER_CHOSEN} and its INT8 version took every
                fastest-round win. The INT8 version was 0.06% faster on NumPy
                and 0.07% slower on PyTorch. The leader was 2.12% ahead of{' '}
                {TRANSFORMER_CHOSEN} on NumPy and 15.16% ahead on PyTorch.
                The repeat run does not confirm a single choice.{' '}
                {TRANSFORMER_LONGER_CHOSEN} is the only row in both top
                groups.
              </p>
            </article>
            <article className="finding">
              <h3>Prune 30% and recover clears the floor on both kernels</h3>
              <p>
                NumPy and PyTorch both pick that configuration under the same
                0.99 floor. Absolute rates differ. The ranking does not.
              </p>
            </article>
            <article className="finding">
              <h3>INT8 is storage, not speed, on these CPUs</h3>
              <p>
                Scaled INT8 keeps the same FLOP count and fewer bytes, and it
                stayed slower than the float baseline in NumPy and in PyTorch.
              </p>
            </article>
            <article className="finding">
              <h3>The classifier refuses low-rank compression</h3>
              <p>
                Half-rank of the large hidden layer alone still clears the
                floor. Half-rank of the classifier alone does not. Version 1’s
                joint low-rank miss was not caused by the big matrix.
              </p>
            </article>
            <article className="finding">
              <h3>GPU timings wait on a real device</h3>
              <p>
                The GPU protocol is implemented. This host has a CUDA wheel and
                no CUDA device, so the published note records the probe instead
                of inventing latency, VRAM, or energy.
              </p>
            </article>
            <article className="finding">
              <h3>Transformer: head prune misses the floor</h3>
              <p>
                Dropping one attention head cuts FLOPs, but 400 recovery steps
                stop at 0.8626, just under 0.8657, and throughput stays near
                2,960/s. FFN prune 30% plus recovery remains the fastest
                qualifying row.
              </p>
            </article>
            <article className="finding">
              <h3>Transformer PyTorch still picks FFN prune</h3>
              <p>
                On the current grid, NumPy and PyTorch both choose FFN prune
                30% plus recovery under the same 0.8657 floor. The combined
                one-head row recovers to 0.8626 and is faster than that choice
                on both kernels, and it still misses the floor.
              </p>
            </article>
            <article className="finding">
              <h3>Combined head and FFN prune misses the floor</h3>
              <p>
                Dropping one head and pruning 30% of the FFN recovers to 0.8626
                at 3,852/s, faster than the floor choice and still under 0.8657.
                The choice stays FFN prune 30% plus recovery.
              </p>
            </article>
            <article className="finding">
              <h3>Block 1 FFN tolerates a 30% cut</h3>
              <p>
                Pruning 30% of the block 1 FFN alone scored 0.8744 with no
                recovery. The same cut in block 0 scored 0.8529 and needed
                recovery to reach 0.8691. One dropped head in block 0 recovered
                only to 0.8644, still under 0.8657. NumPy and PyTorch assign
                those same labels.
              </p>
            </article>
            <article className="finding">
              <h3>800 steps clear the block-0 head miss</h3>
              <p>
                After 800 Adam steps, dropping one head in block 0 scored
                0.8716 and cleared 0.8657. That row measured 2,877.7 examples
                per second, slower than FFN prune 30% plus recovery at
                3,773.2/s in the same run. NumPy and PyTorch both keep that
                ranking on the re-time.
              </p>
            </article>
            <article className="finding">
              <h3>The mixed head and FFN cut clears the floor</h3>
              <p>
                Dropping one head in block 0 and pruning 30% of the block-1 FFN
                scored 0.8277, then 0.8663 after 400 recovery steps. That
                clears 0.8657 at 3,257.9 examples per second, slower than FFN
                prune 30% plus recovery at 3,727.3/s in the same run. NumPy and
                PyTorch both keep that ranking on the re-time.
              </p>
            </article>
            <article className="finding">
              <h3>The same-block head and FFN cut clears the floor</h3>
              <p>
                Dropping one head in block 1 and pruning 30% of the block-1 FFN
                scored 0.8542, then 0.8692 after 400 recovery steps. That
                clears 0.8657 at 3,288.3 examples per second, slower than FFN
                prune 30% plus recovery at 3,761.6/s in the same run. NumPy and
                PyTorch both keep that ranking on the re-time.
              </p>
            </article>
            <article className="finding">
              <h3>The block-0 same-block cut misses the floor</h3>
              <p>
                Dropping one head in block 0 and pruning 30% of the block-0 FFN
                scored 0.8079, then 0.8648 after 400 recovery steps. That still
                misses 0.8657. NumPy and PyTorch both keep that miss, and the
                choice stays FFN prune 30% plus recovery.
              </p>
            </article>
            <article className="finding">
              <h3>The block-1 head and block-0 FFN cut misses the floor</h3>
              <p>
                Dropping one head in block 1 and pruning 30% of the block-0 FFN
                scored 0.8326, then 0.8642 after 400 recovery steps. That still
                misses 0.8657. NumPy and PyTorch both keep that miss, and the
                choice stays FFN prune 30% plus recovery.
              </p>
            </article>
            <article className="finding">
              <h3>800 steps clear the two combination misses</h3>
              <p>
                After 800 Adam steps, the block-0 same-block combination scored
                0.8731 and the remaining mixed-site combination scored 0.8738.
                Both clear 0.8657. They measured 3,248.1 and 3,319.9 examples
                per second, slower than FFN prune 30% plus recovery at
                3,751.1/s in the same run. NumPy and PyTorch both keep that
                ranking on the re-time. The 400-step tables still record the
                misses.
              </p>
            </article>
            <article className="finding">
              <h3>Transformer GPU timings wait on a real device</h3>
              <p>
                The transformer GPU protocol is implemented, and the synthesis
                GPU protocol times the seven rows that include{' '}
                {TRANSFORMER_SYNTHESIS_CHOICE}. This host has a CUDA wheel and
                no CUDA device, so both published notes record the probe
                instead of inventing latency, VRAM, or energy.
              </p>
            </article>
            <article className="finding">
              <h3>INT8 of the floor choice clears and wins this run</h3>
              <p>
                Quantizing ffn prune 30% plus recovery scored 0.8691 on both
                INT8 paths and cleared 0.8657. The NumPy-only note chose scaled
                INT8 at 3,579.0/s. The dual-kernel re-time keeps the clear and
                picks dequant INT8 on both kernels instead; scaled stayed
                slower than the float choice there. The published transformer
                table still chooses the float row.
              </p>
            </article>
            <article className="finding">
              <h3>INT8 of the recovered combinations clears the floor</h3>
              <p>
                Five recovered head-and-FFN combinations already cleared
                0.8657. Quantizing them kept every clear. The NumPy-only run
                chooses dequant INT8 of the 800-step combined row at 0.8685
                and 3,831.0/s. The dual-kernel re-time keeps that choice on
                both kernels: NumPy 3,855.6/s and PyTorch 12,867.9/s. The
                other quantized combinations stay slower than the float
                recovered prune on both kernels. The published transformer
                table is unchanged.
              </p>
            </article>
            <article className="finding">
              <h3>INT8 of the recovered single-site rows clears the floor</h3>
              <p>
                The recovered one-site rows that already cleared 0.8657, and
                the two 800-step head recoveries, kept every clear after
                quantization. The NumPy-only run keeps{' '}
                {TRANSFORMER_INT8_SINGLE_SITE_CHOICE} at 0.8688 and
                3,756.4/s. The dual-kernel re-time keeps that choice on both
                kernels: NumPy 3,754.2/s and PyTorch 11,262.3/s. Every
                quantized row stayed slower than the float recovered prune on
                both kernels. The published transformer table is unchanged.
              </p>
            </article>
            <article className="finding">
              <h3>The single synthesis run chose the combined INT8 row</h3>
              <p>
                One run timed the published transformer choice and the later
                rows that already beat it on both kernels. Both runtimes
                choose {TRANSFORMER_SYNTHESIS_CHOICE}, accuracy 0.8685, at
                3,844.0/s on NumPy and 12,970.5/s on PyTorch. The floor is
                0.8657. The later repeat timing could not separate that INT8
                row from its float version. The published transformer table
                keeps its 400-step choice, {TRANSFORMER_CHOSEN}.
              </p>
            </article>
            <article className="finding">
              <h3>INT8 changes the combined row's speed by less than 0.1%</h3>
              <p>
                Over {CHOICE_REPEAT_ROUNDS} rounds in a balanced order,{' '}
                {TRANSFORMER_LONGER_CHOSEN} and its INT8 version took every
                fastest-round win. The INT8 version was 0.06% faster on NumPy
                and 0.07% slower on PyTorch. The leader was 2.12% ahead of{' '}
                {TRANSFORMER_CHOSEN} on NumPy and 15.16% ahead on PyTorch.
              </p>
            </article>
            <article className="finding">
              <h3>INT8 of the factored rows clears the floor</h3>
              <p>
                Four recovered factored nets already cleared 0.8657.
                Quantizing each thin factor kept every clear. This NumPy run
                chooses {TRANSFORMER_INT8_FACTORED_CHOICE} at 0.8678 and
                3,756.6/s, ahead of the same-run float recovered prune at
                3,745.2/s. The dual-kernel re-time keeps the clear. NumPy
                picks {TRANSFORMER_INT8_FACTORED_RUNTIME_NUMPY_CHOICE} at
                0.8683 and 3,779.6/s. PyTorch picks{' '}
                {TRANSFORMER_INT8_FACTORED_RUNTIME_TORCH_CHOICE} at 0.8678 and
                11,664.2/s. Those two rows are 0.2/s apart on NumPy and 0.6/s
                apart on PyTorch. Both stay faster than the same-run float
                recovered prune on both kernels. The published transformer
                table is unchanged.
              </p>
            </article>
            <article className="finding">
              <h3>Low-rank of the floor choice misses without recovery</h3>
              <p>
                Explicit factors of ffn prune 30% plus recovery scored 0.8614
                at fraction 0.5 and 0.8137 at 0.25, so both miss 0.8657. The
                NumPy-only note looked faster than the float choice. The
                dual-kernel re-time keeps the miss and picks the float
                recovered prune on both kernels; the low-rank speed win did
                not survive. The published transformer table is unchanged.
              </p>
            </article>
            <article className="finding">
              <h3>Post-factor recovery still misses the floor</h3>
              <p>
                A second 400-step recovery raised the factored rows from 0.8614
                and 0.8137 to 0.8630 and 0.8639. Both still miss 0.8657. The
                dual-kernel re-time keeps that miss on both kernels. The
                recovered 0.25 row was faster than the float choice and still
                missed, so both runtimes keep the float recovered prune. The
                published transformer table is unchanged.
              </p>
            </article>
            <article className="finding">
              <h3>800 steps clear the factored floor choice</h3>
              <p>
                After 800 Adam steps from the factored weights, low-rank 0.5
                scored 0.8743 and stayed slower than the float recovered prune.
                Low-rank 0.25 scored 0.8683 and cleared 0.8657. The NumPy-only
                run chose that row because it was slightly faster. The
                dual-kernel re-time keeps both clears and both runtimes pick
                the float recovered prune, which is faster on both kernels. The
                400-step table still records the misses. The published
                transformer table is unchanged.
              </p>
            </article>
            <article className="finding">
              <h3>800 recovery steps clear the near misses</h3>
              <p>
                After 800 Adam steps, the combined one-head row scored 0.8678.
                NumPy and PyTorch both choose that row under the 0.8657 floor.
                The 400-step tables still choose FFN prune 30% plus recovery.
              </p>
            </article>
          </div>
          <p className="footnote">
            Numbers shown here are the published cloud measurements baked into
            the app for review. Re-running the lab on another machine will move
            absolute throughput while accuracy should stay on the same digits.
          </p>
        </section>
      </main>
    </>
  )
}

export default App
