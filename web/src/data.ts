export type FrontierRow = {
  name: string
  accuracy: number
  agreement: number
  flops: number
  bytes: number
  p50Ms: number
  throughput: number
  frontier: boolean
  chosen?: boolean
}

export type LayerPair = {
  layer: string
  method: string
  fraction: number
  plain: number
  recovered: number
  label: 'high' | 'medium' | 'low'
}

export type RuntimeRow = {
  name: string
  accuracy: number
  flops: number
  bytes: number
  numpyThroughput: number
  torchThroughput: number
}

export type TransformerSensitivityPair = {
  site: string
  cut: string
  plain: number
  recovered: number
  throughput: number
  label: 'high' | 'medium' | 'low'
}

export type TransformerSensitivityRuntimeRow = {
  name: string
  accuracy: number
  numpyThroughput: number
  torchThroughput: number
  numpyLabel: string
  torchLabel: string
}

export type LongerRecoveryRow = {
  name: string
  accuracy: number
  flops: number
  bytes: number
  p50Ms: number
  throughput: number
  chosen?: boolean
}

export type GpuProbe = {
  cudaAvailable: boolean
  deviceCount: number
  deviceName: string | null
  torchVersion: string
  cudaBuild: string | null
  nvmlAvailable: boolean
  nvmlDetail: string
  measured: boolean
}

export type TransformerRow = {
  name: string
  accuracy: number
  flops: number
  bytes: number
  p50Ms: number
  throughput: number
  chosen?: boolean
}

export type TransformerRuntimeRow = {
  name: string
  accuracy: number
  flops: number
  bytes: number
  numpyThroughput: number
  torchThroughput: number
}

export const FLOOR = 0.8739
export const BASELINE_ACCURACY = 0.8827
export const CHOSEN = 'prune 30% + recover'

export const TRANSFORMER_FLOOR = 0.8657
export const TRANSFORMER_BASELINE = 0.8744
export const TRANSFORMER_CHOSEN = 'ffn prune 30% + recover'
export const TRANSFORMER_LONGER_CHOSEN = 'head prune 1 + ffn prune 30% + recover 800'
export const TRANSFORMER_INT8_CHOICE = 'int8 scaled of ffn prune 30% + recover'
export const TRANSFORMER_INT8_RUNTIME_CHOICE = 'int8 of ffn prune 30% + recover'
export const TRANSFORMER_INT8_RECOVERED_CHOICE =
  'int8 of head prune 1 + ffn prune 30% + recover 800'
export const TRANSFORMER_INT8_RECOVERED_RUNTIME_CHOICE =
  'int8 of head prune 1 + ffn prune 30% + recover 800'
export const TRANSFORMER_INT8_SINGLE_SITE_CHOICE = 'ffn prune 30% + recover'
export const TRANSFORMER_INT8_SINGLE_SITE_RUNTIME_CHOICE = 'ffn prune 30% + recover'
export const TRANSFORMER_INT8_FACTORED_CHOICE =
  'int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800'
export const TRANSFORMER_INT8_FACTORED_RUNTIME_NUMPY_CHOICE =
  'ffn low-rank 0.25 of ffn prune 30% + recover + recover 800'
export const TRANSFORMER_INT8_FACTORED_RUNTIME_TORCH_CHOICE =
  'int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800'
export const TRANSFORMER_SYNTHESIS_CHOICE =
  'int8 of head prune 1 + ffn prune 30% + recover 800'
export const TRANSFORMER_LOWRANK_CHOICE = 'ffn prune 30% + recover'
export const TRANSFORMER_LOWRANK_RUNTIME_CHOICE = 'ffn prune 30% + recover'
export const TRANSFORMER_LOWRANK_RECOVERY_CHOICE = 'ffn prune 30% + recover'
export const TRANSFORMER_LOWRANK_RECOVERY_RUNTIME_CHOICE = 'ffn prune 30% + recover'
export const TRANSFORMER_LOWRANK_LONGER_CHOICE =
  'ffn low-rank 0.25 of ffn prune 30% + recover + recover 800'
export const TRANSFORMER_LOWRANK_LONGER_RUNTIME_CHOICE = 'ffn prune 30% + recover'

/** Published probe from the cloud host. Replace when a CUDA run lands. */
export const gpuProbe: GpuProbe = {
  cudaAvailable: false,
  deviceCount: 0,
  deviceName: null,
  torchVersion: '2.15.0+cu132',
  cudaBuild: '13.2',
  nvmlAvailable: false,
  nvmlDetail: 'NVML Shared Library Not Found',
  measured: false,
}

/** Published transformer GPU probe from the cloud host. Replace when a CUDA run lands. */
export const transformerGpuProbe: GpuProbe = {
  cudaAvailable: false,
  deviceCount: 0,
  deviceName: null,
  torchVersion: '2.15.0+cu132',
  cudaBuild: '13.2',
  nvmlAvailable: false,
  nvmlDetail: 'NVML unavailable: NVML Shared Library Not Found',
  measured: false,
}

/** Published synthesis GPU probe from the cloud host. Replace when a CUDA run lands. */
export const synthesisGpuProbe: GpuProbe = {
  cudaAvailable: false,
  deviceCount: 0,
  deviceName: null,
  torchVersion: '2.15.0+cu132',
  cudaBuild: '13.2',
  nvmlAvailable: false,
  nvmlDetail: 'NVML unavailable: NVML Shared Library Not Found',
  measured: false,
}

export const frontierRows: FrontierRow[] = [
  { name: 'baseline', accuracy: 0.8827, agreement: 1.0, flops: 218368, bytes: 875088, p50Ms: 0.24, throughput: 260309.4, frontier: false },
  { name: 'int8 dequant', accuracy: 0.8825, agreement: 0.9968, flops: 218368, bytes: 112416, p50Ms: 0.238, throughput: 265830.9, frontier: false },
  { name: 'int8 scaled', accuracy: 0.8825, agreement: 0.9968, flops: 218368, bytes: 112416, p50Ms: 0.279, throughput: 223858.9, frontier: false },
  { name: 'prune 10%', accuracy: 0.8783, agreement: 0.9511, flops: 196504, bytes: 787488, p50Ms: 0.223, throughput: 280927.4, frontier: false },
  { name: 'prune 10% + recover', accuracy: 0.8841, agreement: 0.9411, flops: 196504, bytes: 787488, p50Ms: 0.225, throughput: 276679.8, frontier: false },
  { name: 'prune 20%', accuracy: 0.8515, agreement: 0.9013, flops: 173256, bytes: 694344, p50Ms: 0.214, throughput: 294019.6, frontier: false },
  { name: 'prune 20% + recover', accuracy: 0.8853, agreement: 0.9454, flops: 173256, bytes: 694344, p50Ms: 0.216, throughput: 289813.8, frontier: false },
  { name: 'prune 30%', accuracy: 0.8013, agreement: 0.8423, flops: 150120, bytes: 601640, p50Ms: 0.182, throughput: 342932.1, frontier: false },
  { name: 'prune 30% + recover', accuracy: 0.8819, agreement: 0.9412, flops: 150120, bytes: 601640, p50Ms: 0.183, throughput: 342569.4, frontier: true, chosen: true },
  { name: 'low-rank 0.5', accuracy: 0.5635, agreement: 0.5779, flops: 129764, bytes: 521480, p50Ms: 0.169, throughput: 370840.8, frontier: false },
  { name: 'low-rank 0.5 + recover', accuracy: 0.8469, agreement: 0.8787, flops: 129764, bytes: 521480, p50Ms: 0.174, throughput: 362042.6, frontier: true },
  { name: 'low-rank 0.25', accuracy: 0.4293, agreement: 0.4311, flops: 64808, bytes: 261248, p50Ms: 0.107, throughput: 584408.3, frontier: true },
  { name: 'low-rank 0.25 + recover', accuracy: 0.6953, agreement: 0.7140, flops: 64808, bytes: 261248, p50Ms: 0.112, throughput: 552532.6, frontier: true },
  { name: 'prune 20% + low-rank 0.5', accuracy: 0.5712, agreement: 0.5830, flops: 99154, bytes: 398592, p50Ms: 0.157, throughput: 396050.6, frontier: false },
  { name: 'prune 20% + low-rank 0.5 + recover', accuracy: 0.8429, agreement: 0.8789, flops: 99154, bytes: 398592, p50Ms: 0.163, throughput: 382339.0, frontier: true },
  { name: 'int8 of prune 20% + recover', accuracy: 0.8853, agreement: 0.9459, flops: 173256, bytes: 89268, p50Ms: 0.213, throughput: 293393.9, frontier: true },
  { name: 'int8 of low-rank 0.5 + recover', accuracy: 0.8468, agreement: 0.8796, flops: 129764, bytes: 69730, p50Ms: 0.172, throughput: 363089.2, frontier: true },
]

export const layerPairs: LayerPair[] = [
  { layer: 'hidden 128', method: 'prune', fraction: 0.1, plain: 0.8782, recovered: 0.887, label: 'high' },
  { layer: 'hidden 128', method: 'prune', fraction: 0.2, plain: 0.8657, recovered: 0.8809, label: 'medium' },
  { layer: 'hidden 128', method: 'prune', fraction: 0.3, plain: 0.7938, recovered: 0.8845, label: 'medium' },
  { layer: 'hidden 64', method: 'prune', fraction: 0.1, plain: 0.883, recovered: 0.8826, label: 'high' },
  { layer: 'hidden 64', method: 'prune', fraction: 0.2, plain: 0.8638, recovered: 0.8821, label: 'medium' },
  { layer: 'hidden 64', method: 'prune', fraction: 0.3, plain: 0.8543, recovered: 0.8814, label: 'medium' },
  { layer: 'hidden 128', method: 'low-rank', fraction: 0.5, plain: 0.8777, recovered: 0.8681, label: 'high' },
  { layer: 'hidden 128', method: 'low-rank', fraction: 0.25, plain: 0.8497, recovered: 0.8619, label: 'low' },
  { layer: 'hidden 64', method: 'low-rank', fraction: 0.5, plain: 0.8793, recovered: 0.8797, label: 'high' },
  { layer: 'hidden 64', method: 'low-rank', fraction: 0.25, plain: 0.8583, recovered: 0.8811, label: 'medium' },
  { layer: 'classifier', method: 'low-rank', fraction: 0.5, plain: 0.5827, recovered: 0.8705, label: 'low' },
  { layer: 'classifier', method: 'low-rank', fraction: 0.25, plain: 0.4298, recovered: 0.7619, label: 'low' },
]

export const runtimeRows: RuntimeRow[] = [
  { name: 'baseline', accuracy: 0.8827, flops: 218368, bytes: 875088, numpyThroughput: 263007.4, torchThroughput: 348728.7 },
  { name: 'int8 dequant', accuracy: 0.8825, flops: 218368, bytes: 112416, numpyThroughput: 262830.0, torchThroughput: 366000.6 },
  { name: 'int8 scaled', accuracy: 0.8825, flops: 218368, bytes: 112416, numpyThroughput: 232433.3, torchThroughput: 302432.8 },
  { name: 'prune 10%', accuracy: 0.8783, flops: 196504, bytes: 787488, numpyThroughput: 275876.6, torchThroughput: 389555.2 },
  { name: 'prune 10% + recover', accuracy: 0.8841, flops: 196504, bytes: 787488, numpyThroughput: 219470.7, torchThroughput: 313154.2 },
  { name: 'prune 20%', accuracy: 0.8515, flops: 173256, bytes: 694344, numpyThroughput: 291884.8, torchThroughput: 439180.3 },
  { name: 'prune 20% + recover', accuracy: 0.8853, flops: 173256, bytes: 694344, numpyThroughput: 293995.6, torchThroughput: 443629.7 },
  { name: 'prune 30%', accuracy: 0.8013, flops: 150120, bytes: 601640, numpyThroughput: 346553.1, torchThroughput: 481443.9 },
  { name: 'prune 30% + recover', accuracy: 0.8819, flops: 150120, bytes: 601640, numpyThroughput: 345846.8, torchThroughput: 486165.4 },
  { name: 'low-rank 0.5', accuracy: 0.5635, flops: 129764, bytes: 521480, numpyThroughput: 375115.1, torchThroughput: 484411.2 },
  { name: 'low-rank 0.5 + recover', accuracy: 0.8469, flops: 129764, bytes: 521480, numpyThroughput: 361891.0, torchThroughput: 473299.5 },
  { name: 'low-rank 0.25', accuracy: 0.4293, flops: 64808, bytes: 261248, numpyThroughput: 576453.3, torchThroughput: 725102.5 },
  { name: 'low-rank 0.25 + recover', accuracy: 0.6953, flops: 64808, bytes: 261248, numpyThroughput: 551987.3, torchThroughput: 686991.4 },
  { name: 'prune 20% + low-rank 0.5', accuracy: 0.5712, flops: 99154, bytes: 398592, numpyThroughput: 329446.1, torchThroughput: 530211.8 },
  { name: 'prune 20% + low-rank 0.5 + recover', accuracy: 0.8429, flops: 99154, bytes: 398592, numpyThroughput: 392218.1, torchThroughput: 521497.1 },
  { name: 'int8 of prune 20% + recover', accuracy: 0.8853, flops: 173256, bytes: 89268, numpyThroughput: 290633.4, torchThroughput: 440255.7 },
  { name: 'int8 of low-rank 0.5 + recover', accuracy: 0.8468, flops: 129764, bytes: 69730, numpyThroughput: 356922.5, torchThroughput: 471343.3 },
]

export const transformerRows: TransformerRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, p50Ms: 22.327, throughput: 2862.2 },
  { name: 'int8 dequant', accuracy: 0.8742, flops: 2477824, bytes: 576592, p50Ms: 22.289, throughput: 2870.6 },
  { name: 'int8 scaled', accuracy: 0.8742, flops: 2477824, bytes: 99168, p50Ms: 22.763, throughput: 2811.2 },
  { name: 'ffn prune 10%', accuracy: 0.8713, flops: 2373376, bytes: 551824, p50Ms: 20.557, throughput: 3110.9 },
  { name: 'ffn prune 10% + recover', accuracy: 0.8744, flops: 2373376, bytes: 551824, p50Ms: 20.399, throughput: 3134.3 },
  { name: 'ffn prune 20%', accuracy: 0.8628, flops: 2260224, bytes: 524992, p50Ms: 18.868, throughput: 3389.0 },
  { name: 'ffn prune 20% + recover', accuracy: 0.8729, flops: 2260224, bytes: 524992, p50Ms: 18.923, throughput: 3379.4 },
  { name: 'ffn prune 30%', accuracy: 0.8547, flops: 2147072, bytes: 498160, p50Ms: 17.088, throughput: 3745.1 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, p50Ms: 17.068, throughput: 3746.5, chosen: true },
  { name: 'ffn low-rank 0.5', accuracy: 0.8612, flops: 2199296, bytes: 512080, p50Ms: 22.1, throughput: 2894.4 },
  { name: 'ffn low-rank 0.5 + recover', accuracy: 0.8667, flops: 2199296, bytes: 512080, p50Ms: 22.228, throughput: 2877.3 },
  { name: 'ffn low-rank 0.25', accuracy: 0.7761, flops: 1781504, bytes: 413264, p50Ms: 22.215, throughput: 2879.5 },
  { name: 'ffn low-rank 0.25 + recover', accuracy: 0.8628, flops: 1781504, bytes: 413264, p50Ms: 21.841, throughput: 2928.5 },
  { name: 'ffn prune 20% + low-rank 0.5', accuracy: 0.8530, flops: 2090496, bytes: 486080, p50Ms: 18.881, throughput: 3387.8 },
  { name: 'ffn prune 20% + low-rank 0.5 + recover', accuracy: 0.8658, flops: 2090496, bytes: 486080, p50Ms: 19.054, throughput: 3354.7 },
  { name: 'int8 of ffn prune 20% + recover', accuracy: 0.8730, flops: 2260224, bytes: 524992, p50Ms: 18.936, throughput: 3378.2 },
  { name: 'int8 scaled of ffn prune 20% + recover', accuracy: 0.8730, flops: 2260224, bytes: 91968, p50Ms: 19.398, throughput: 3298.2 },
  { name: 'head prune 1', accuracy: 0.8138, flops: 2162304, bytes: 510288, p50Ms: 21.631, throughput: 2950.7 },
  { name: 'head prune 1 + recover', accuracy: 0.8626, flops: 2162304, bytes: 510288, p50Ms: 21.667, throughput: 2952.0 },
  { name: 'head prune 2', accuracy: 0.5844, flops: 1846784, bytes: 443984, p50Ms: 20.507, throughput: 3118.8 },
  { name: 'head prune 2 + recover', accuracy: 0.8466, flops: 1846784, bytes: 443984, p50Ms: 21.405, throughput: 2987.3 },
  { name: 'head prune 1 + ffn prune 30%', accuracy: 0.7855, flops: 1831552, bytes: 431856, p50Ms: 16.514, throughput: 3871.9 },
  { name: 'head prune 1 + ffn prune 30% + recover', accuracy: 0.8626, flops: 1831552, bytes: 431856, p50Ms: 16.594, throughput: 3852.4 },
  { name: 'head prune 2 + ffn prune 30%', accuracy: 0.5174, flops: 1516032, bytes: 365552, p50Ms: 15.508, throughput: 4107.5 },
  { name: 'head prune 2 + ffn prune 30% + recover', accuracy: 0.8423, flops: 1516032, bytes: 365552, p50Ms: 16.276, throughput: 3920.9 },
]

export const transformerRuntimeRows: TransformerRuntimeRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, numpyThroughput: 2880.8, torchThroughput: 9906.1 },
  { name: 'int8 dequant', accuracy: 0.8742, flops: 2477824, bytes: 576592, numpyThroughput: 2874.6, torchThroughput: 9777.0 },
  { name: 'int8 scaled', accuracy: 0.8742, flops: 2477824, bytes: 99168, numpyThroughput: 2779.5, torchThroughput: 8957.0 },
  { name: 'ffn prune 10%', accuracy: 0.8713, flops: 2373376, bytes: 551824, numpyThroughput: 3116.6, torchThroughput: 10183.6 },
  { name: 'ffn prune 10% + recover', accuracy: 0.8744, flops: 2373376, bytes: 551824, numpyThroughput: 3142.9, torchThroughput: 10273.3 },
  { name: 'ffn prune 20%', accuracy: 0.8628, flops: 2260224, bytes: 524992, numpyThroughput: 3286.5, torchThroughput: 10536.9 },
  { name: 'ffn prune 20% + recover', accuracy: 0.8729, flops: 2260224, bytes: 524992, numpyThroughput: 3374.3, torchThroughput: 10718.9 },
  { name: 'ffn prune 30%', accuracy: 0.8547, flops: 2147072, bytes: 498160, numpyThroughput: 3741.5, torchThroughput: 11059.9 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, numpyThroughput: 3751.3, torchThroughput: 11088.7 },
  { name: 'ffn low-rank 0.5', accuracy: 0.8612, flops: 2199296, bytes: 512080, numpyThroughput: 2887.8, torchThroughput: 9799.9 },
  { name: 'ffn low-rank 0.5 + recover', accuracy: 0.8667, flops: 2199296, bytes: 512080, numpyThroughput: 2873.1, torchThroughput: 9813.2 },
  { name: 'ffn low-rank 0.25', accuracy: 0.7761, flops: 1781504, bytes: 413264, numpyThroughput: 2875.8, torchThroughput: 10318.4 },
  { name: 'ffn low-rank 0.25 + recover', accuracy: 0.8628, flops: 1781504, bytes: 413264, numpyThroughput: 2943.0, torchThroughput: 10478.2 },
  { name: 'ffn prune 20% + low-rank 0.5', accuracy: 0.8530, flops: 2090496, bytes: 486080, numpyThroughput: 3288.2, torchThroughput: 10345.0 },
  { name: 'ffn prune 20% + low-rank 0.5 + recover', accuracy: 0.8658, flops: 2090496, bytes: 486080, numpyThroughput: 3380.7, torchThroughput: 10913.2 },
  { name: 'int8 of ffn prune 20% + recover', accuracy: 0.8730, flops: 2260224, bytes: 524992, numpyThroughput: 3386.2, torchThroughput: 10764.2 },
  { name: 'int8 scaled of ffn prune 20% + recover', accuracy: 0.8730, flops: 2260224, bytes: 91968, numpyThroughput: 3298.5, torchThroughput: 10154.4 },
  { name: 'head prune 1', accuracy: 0.8138, flops: 2162304, bytes: 510288, numpyThroughput: 2962.2, torchThroughput: 11241.8 },
  { name: 'head prune 1 + recover', accuracy: 0.8626, flops: 2162304, bytes: 510288, numpyThroughput: 2953.6, torchThroughput: 11265.6 },
  { name: 'head prune 2', accuracy: 0.5844, flops: 1846784, bytes: 443984, numpyThroughput: 3119.2, torchThroughput: 12634.1 },
  { name: 'head prune 2 + recover', accuracy: 0.8466, flops: 1846784, bytes: 443984, numpyThroughput: 2985.1, torchThroughput: 12602.9 },
  { name: 'head prune 1 + ffn prune 30%', accuracy: 0.7855, flops: 1831552, bytes: 431856, numpyThroughput: 3889.9, torchThroughput: 13151.8 },
  { name: 'head prune 1 + ffn prune 30% + recover', accuracy: 0.8626, flops: 1831552, bytes: 431856, numpyThroughput: 3856.2, torchThroughput: 13090.4 },
  { name: 'head prune 2 + ffn prune 30%', accuracy: 0.5174, flops: 1516032, bytes: 365552, numpyThroughput: 4154.3, torchThroughput: 15225.0 },
  { name: 'head prune 2 + ffn prune 30% + recover', accuracy: 0.8423, flops: 1516032, bytes: 365552, numpyThroughput: 3947.4, torchThroughput: 14994.1 },
]

export const longerRecoveryRows: LongerRecoveryRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, p50Ms: 22.179, throughput: 2881.5 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, p50Ms: 17.036, throughput: 3755.4 },
  { name: 'head prune 1 + recover', accuracy: 0.8626, flops: 2162304, bytes: 510288, p50Ms: 21.659, throughput: 2953.8 },
  { name: 'head prune 1 + recover 800', accuracy: 0.8714, flops: 2162304, bytes: 510288, p50Ms: 21.972, throughput: 2909.9 },
  { name: 'head prune 1 + ffn prune 30% + recover', accuracy: 0.8626, flops: 1831552, bytes: 431856, p50Ms: 16.424, throughput: 3896.7 },
  { name: 'head prune 1 + ffn prune 30% + recover 800', accuracy: 0.8678, flops: 1831552, bytes: 431856, p50Ms: 16.547, throughput: 3864.4, chosen: true },
]

export const block0SameBlockRows: LongerRecoveryRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, p50Ms: 22.319, throughput: 2863.9 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, p50Ms: 17.101, throughput: 3740.3, chosen: true },
  { name: 'block 0 ffn prune 30%', accuracy: 0.8529, flops: 2312448, bytes: 537376, p50Ms: 19.427, throughput: 3292.8 },
  { name: 'block 0 head prune 1 + recover', accuracy: 0.8644, flops: 2320064, bytes: 543440, p50Ms: 22.044, throughput: 2900.1 },
  { name: 'block 0 head prune 1 + block 0 ffn prune 30%', accuracy: 0.8079, flops: 2154688, bytes: 504224, p50Ms: 18.964, throughput: 3372.6 },
  { name: 'block 0 head prune 1 + block 0 ffn prune 30% + recover', accuracy: 0.8648, flops: 2154688, bytes: 504224, p50Ms: 19.248, throughput: 3318.5 },
]

export const block1HeadBlock0FfnRows: LongerRecoveryRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, p50Ms: 22.408, throughput: 2818.7 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, p50Ms: 17.340, throughput: 3666.7, chosen: true },
  { name: 'block 0 ffn prune 30%', accuracy: 0.8529, flops: 2312448, bytes: 537376, p50Ms: 19.512, throughput: 3276.2 },
  { name: 'block 1 head prune 1 + recover', accuracy: 0.8678, flops: 2320064, bytes: 543440, p50Ms: 21.990, throughput: 2909.5 },
  { name: 'block 1 head prune 1 + block 0 ffn prune 30%', accuracy: 0.8326, flops: 2154688, bytes: 504224, p50Ms: 19.277, throughput: 3316.7 },
  { name: 'block 1 head prune 1 + block 0 ffn prune 30% + recover', accuracy: 0.8642, flops: 2154688, bytes: 504224, p50Ms: 19.220, throughput: 3320.2 },
]

export const combinationLongerRecoveryRows: LongerRecoveryRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, p50Ms: 22.139, throughput: 2888.6 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, p50Ms: 17.046, throughput: 3751.1, chosen: true },
  { name: 'block 0 head prune 1 + block 0 ffn prune 30% + recover', accuracy: 0.8648, flops: 2154688, bytes: 504224, p50Ms: 19.500, throughput: 3279.4 },
  { name: 'block 0 head prune 1 + block 0 ffn prune 30% + recover 800', accuracy: 0.8731, flops: 2154688, bytes: 504224, p50Ms: 19.695, throughput: 3248.1 },
  { name: 'block 1 head prune 1 + block 0 ffn prune 30% + recover', accuracy: 0.8642, flops: 2154688, bytes: 504224, p50Ms: 19.161, throughput: 3339.1 },
  { name: 'block 1 head prune 1 + block 0 ffn prune 30% + recover 800', accuracy: 0.8738, flops: 2154688, bytes: 504224, p50Ms: 19.257, throughput: 3319.9 },
]

export const int8ChoiceRows: LongerRecoveryRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, p50Ms: 24.328, throughput: 2625.8 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, p50Ms: 18.693, throughput: 3417.8 },
  { name: 'int8 of ffn prune 30% + recover', accuracy: 0.8691, flops: 2147072, bytes: 498160, p50Ms: 18.089, throughput: 3540.1 },
  { name: 'int8 scaled of ffn prune 30% + recover', accuracy: 0.8691, flops: 2147072, bytes: 88224, p50Ms: 17.848, throughput: 3579.0, chosen: true },
]

export const int8ChoiceRuntimeRows: RuntimeRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, numpyThroughput: 2690.4, torchThroughput: 9212.1 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, numpyThroughput: 3488.5, torchThroughput: 10494.7 },
  { name: 'int8 of ffn prune 30% + recover', accuracy: 0.8691, flops: 2147072, bytes: 498160, numpyThroughput: 3496.1, torchThroughput: 10794.6 },
  { name: 'int8 scaled of ffn prune 30% + recover', accuracy: 0.8691, flops: 2147072, bytes: 88224, numpyThroughput: 3362.0, torchThroughput: 9663.8 },
]

export const int8RecoveredCombinationRows: LongerRecoveryRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, p50Ms: 22.184, throughput: 2882.5 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, p50Ms: 16.979, throughput: 3767.9 },
  { name: 'head prune 1 + ffn prune 30% + recover 800', accuracy: 0.8678, flops: 1831552, bytes: 431856, p50Ms: 16.636, throughput: 3793.1 },
  { name: 'int8 of head prune 1 + ffn prune 30% + recover 800', accuracy: 0.8685, flops: 1831552, bytes: 431856, p50Ms: 16.692, throughput: 3831.0, chosen: true },
  { name: 'int8 scaled of head prune 1 + ffn prune 30% + recover 800', accuracy: 0.8685, flops: 1831552, bytes: 78496, p50Ms: 17.125, throughput: 3735.0 },
  { name: 'block 0 head prune 1 + block 1 ffn prune 30% + recover', accuracy: 0.8663, flops: 2154688, bytes: 504224, p50Ms: 19.562, throughput: 3268.9 },
  { name: 'int8 of block 0 head prune 1 + block 1 ffn prune 30% + recover', accuracy: 0.8668, flops: 2154688, bytes: 504224, p50Ms: 19.552, throughput: 3271.2 },
  { name: 'int8 scaled of block 0 head prune 1 + block 1 ffn prune 30% + recover', accuracy: 0.8668, flops: 2154688, bytes: 88832, p50Ms: 20.185, throughput: 3166.5 },
  { name: 'block 1 head prune 1 + block 1 ffn prune 30% + recover', accuracy: 0.8692, flops: 2154688, bytes: 504224, p50Ms: 19.591, throughput: 3264.4 },
  { name: 'int8 of block 1 head prune 1 + block 1 ffn prune 30% + recover', accuracy: 0.8690, flops: 2154688, bytes: 504224, p50Ms: 19.586, throughput: 3263.0 },
  { name: 'int8 scaled of block 1 head prune 1 + block 1 ffn prune 30% + recover', accuracy: 0.8690, flops: 2154688, bytes: 88832, p50Ms: 20.087, throughput: 3184.2 },
  { name: 'block 0 head prune 1 + block 0 ffn prune 30% + recover 800', accuracy: 0.8731, flops: 2154688, bytes: 504224, p50Ms: 19.780, throughput: 3232.4 },
  { name: 'int8 of block 0 head prune 1 + block 0 ffn prune 30% + recover 800', accuracy: 0.8725, flops: 2154688, bytes: 504224, p50Ms: 19.642, throughput: 3250.1 },
  { name: 'int8 scaled of block 0 head prune 1 + block 0 ffn prune 30% + recover 800', accuracy: 0.8725, flops: 2154688, bytes: 88832, p50Ms: 20.116, throughput: 3177.0 },
  { name: 'block 1 head prune 1 + block 0 ffn prune 30% + recover 800', accuracy: 0.8738, flops: 2154688, bytes: 504224, p50Ms: 19.394, throughput: 3296.3 },
  { name: 'int8 of block 1 head prune 1 + block 0 ffn prune 30% + recover 800', accuracy: 0.8742, flops: 2154688, bytes: 504224, p50Ms: 19.225, throughput: 3324.6 },
  { name: 'int8 scaled of block 1 head prune 1 + block 0 ffn prune 30% + recover 800', accuracy: 0.8742, flops: 2154688, bytes: 88832, p50Ms: 19.701, throughput: 3244.4 },
]

export const int8RecoveredSingleSiteRows: LongerRecoveryRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, p50Ms: 22.231, throughput: 2874.5 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, p50Ms: 17.004, throughput: 3756.4, chosen: true },
  { name: 'block 0 ffn prune 10% + recover', accuracy: 0.8728, flops: 2425600, bytes: 564208, p50Ms: 21.242, throughput: 3007.8 },
  { name: 'int8 of block 0 ffn prune 10% + recover', accuracy: 0.8728, flops: 2425600, bytes: 564208, p50Ms: 21.101, throughput: 3030.7 },
  { name: 'int8 scaled of block 0 ffn prune 10% + recover', accuracy: 0.8728, flops: 2425600, bytes: 97440, p50Ms: 21.870, throughput: 2921.9 },
  { name: 'block 0 ffn prune 20% + recover', accuracy: 0.8727, flops: 2369024, bytes: 550792, p50Ms: 20.309, throughput: 3148.4 },
  { name: 'int8 of block 0 ffn prune 20% + recover', accuracy: 0.8727, flops: 2369024, bytes: 550792, p50Ms: 20.273, throughput: 3151.8 },
  { name: 'int8 scaled of block 0 ffn prune 20% + recover', accuracy: 0.8727, flops: 2369024, bytes: 95568, p50Ms: 20.916, throughput: 3057.6 },
  { name: 'block 0 ffn prune 30% + recover', accuracy: 0.8691, flops: 2312448, bytes: 537376, p50Ms: 19.325, throughput: 3309.8 },
  { name: 'int8 of block 0 ffn prune 30% + recover', accuracy: 0.8689, flops: 2312448, bytes: 537376, p50Ms: 19.319, throughput: 3308.4 },
  { name: 'int8 scaled of block 0 ffn prune 30% + recover', accuracy: 0.8689, flops: 2312448, bytes: 93696, p50Ms: 19.998, throughput: 3198.0 },
  { name: 'block 1 ffn prune 10% + recover', accuracy: 0.8721, flops: 2425600, bytes: 564208, p50Ms: 21.181, throughput: 3019.5 },
  { name: 'int8 of block 1 ffn prune 10% + recover', accuracy: 0.8715, flops: 2425600, bytes: 564208, p50Ms: 21.220, throughput: 3013.3 },
  { name: 'int8 scaled of block 1 ffn prune 10% + recover', accuracy: 0.8715, flops: 2425600, bytes: 97440, p50Ms: 21.891, throughput: 2922.1 },
  { name: 'block 1 ffn prune 20% + recover', accuracy: 0.8742, flops: 2369024, bytes: 550792, p50Ms: 20.496, throughput: 3120.8 },
  { name: 'int8 of block 1 ffn prune 20% + recover', accuracy: 0.8739, flops: 2369024, bytes: 550792, p50Ms: 20.493, throughput: 3120.1 },
  { name: 'int8 scaled of block 1 ffn prune 20% + recover', accuracy: 0.8739, flops: 2369024, bytes: 95568, p50Ms: 21.432, throughput: 2978.5 },
  { name: 'block 1 ffn prune 30% + recover', accuracy: 0.8722, flops: 2312448, bytes: 537376, p50Ms: 19.821, throughput: 3223.9 },
  { name: 'int8 of block 1 ffn prune 30% + recover', accuracy: 0.8720, flops: 2312448, bytes: 537376, p50Ms: 19.838, throughput: 3205.5 },
  { name: 'int8 scaled of block 1 ffn prune 30% + recover', accuracy: 0.8720, flops: 2312448, bytes: 93696, p50Ms: 20.521, throughput: 3116.3 },
  { name: 'block 1 head prune 1 + recover', accuracy: 0.8678, flops: 2320064, bytes: 543440, p50Ms: 21.954, throughput: 2908.8 },
  { name: 'int8 of block 1 head prune 1 + recover', accuracy: 0.8681, flops: 2320064, bytes: 543440, p50Ms: 21.820, throughput: 2929.6 },
  { name: 'int8 scaled of block 1 head prune 1 + recover', accuracy: 0.8681, flops: 2320064, bytes: 94304, p50Ms: 22.865, throughput: 2791.8 },
  { name: 'block 0 head prune 1 + recover 800', accuracy: 0.8716, flops: 2320064, bytes: 543440, p50Ms: 22.367, throughput: 2836.8 },
  { name: 'int8 of block 0 head prune 1 + recover 800', accuracy: 0.8719, flops: 2320064, bytes: 543440, p50Ms: 22.286, throughput: 2869.9 },
  { name: 'int8 scaled of block 0 head prune 1 + recover 800', accuracy: 0.8719, flops: 2320064, bytes: 94304, p50Ms: 22.929, throughput: 2787.3 },
  { name: 'head prune 1 + recover 800', accuracy: 0.8714, flops: 2162304, bytes: 510288, p50Ms: 21.945, throughput: 2911.1 },
  { name: 'int8 of head prune 1 + recover 800', accuracy: 0.8708, flops: 2162304, bytes: 510288, p50Ms: 21.951, throughput: 2910.8 },
  { name: 'int8 scaled of head prune 1 + recover 800', accuracy: 0.8708, flops: 2162304, bytes: 89440, p50Ms: 22.515, throughput: 2840.4 },
]

export const int8FactoredRows: LongerRecoveryRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, p50Ms: 22.372, throughput: 2858.8 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, p50Ms: 17.073, throughput: 3745.2 },
  { name: 'ffn low-rank 0.5 + recover', accuracy: 0.8667, flops: 2199296, bytes: 512080, p50Ms: 22.456, throughput: 2844.0 },
  { name: 'int8 of ffn low-rank 0.5 + recover', accuracy: 0.8660, flops: 2199296, bytes: 512080, p50Ms: 22.381, throughput: 2856.4 },
  { name: 'int8 scaled of ffn low-rank 0.5 + recover', accuracy: 0.8660, flops: 2199296, bytes: 93024, p50Ms: 23.186, throughput: 2758.2 },
  { name: 'ffn prune 20% + low-rank 0.5 + recover', accuracy: 0.8658, flops: 2090496, bytes: 486080, p50Ms: 19.128, throughput: 3335.2 },
  { name: 'int8 of ffn prune 20% + low-rank 0.5 + recover', accuracy: 0.8657, flops: 2090496, bytes: 486080, p50Ms: 19.180, throughput: 3322.0 },
  { name: 'int8 scaled of ffn prune 20% + low-rank 0.5 + recover', accuracy: 0.8657, flops: 2090496, bytes: 89024, p50Ms: 19.783, throughput: 3231.1 },
  { name: 'ffn low-rank 0.5 of ffn prune 30% + recover + recover 800', accuracy: 0.8743, flops: 2033920, bytes: 472560, p50Ms: 17.507, throughput: 3651.2 },
  { name: 'int8 of ffn low-rank 0.5 of ffn prune 30% + recover + recover 800', accuracy: 0.8742, flops: 2033920, bytes: 472560, p50Ms: 17.484, throughput: 3653.9 },
  { name: 'int8 scaled of ffn low-rank 0.5 of ffn prune 30% + recover + recover 800', accuracy: 0.8742, flops: 2033920, bytes: 86944, p50Ms: 18.216, throughput: 3510.5 },
  { name: 'ffn low-rank 0.25 of ffn prune 30% + recover + recover 800', accuracy: 0.8683, flops: 1698816, bytes: 393200, p50Ms: 17.068, throughput: 3748.4 },
  { name: 'int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800', accuracy: 0.8678, flops: 1698816, bytes: 393200, p50Ms: 17.019, throughput: 3756.6, chosen: true },
  { name: 'int8 scaled of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800', accuracy: 0.8678, flops: 1698816, bytes: 76064, p50Ms: 17.752, throughput: 3603.3 },
]

export const int8FactoredRuntimeRows: RuntimeRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, numpyThroughput: 2853.1, torchThroughput: 9518.8 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, numpyThroughput: 3747.1, torchThroughput: 11025.9 },
  { name: 'ffn low-rank 0.5 + recover', accuracy: 0.8667, flops: 2199296, bytes: 512080, numpyThroughput: 2878.6, torchThroughput: 9757.7 },
  { name: 'int8 of ffn low-rank 0.5 + recover', accuracy: 0.8660, flops: 2199296, bytes: 512080, numpyThroughput: 2880.4, torchThroughput: 9743.0 },
  { name: 'int8 scaled of ffn low-rank 0.5 + recover', accuracy: 0.8660, flops: 2199296, bytes: 93024, numpyThroughput: 2782.9, torchThroughput: 8713.3 },
  { name: 'ffn prune 20% + low-rank 0.5 + recover', accuracy: 0.8658, flops: 2090496, bytes: 486080, numpyThroughput: 3376.6, torchThroughput: 10617.9 },
  { name: 'int8 of ffn prune 20% + low-rank 0.5 + recover', accuracy: 0.8657, flops: 2090496, bytes: 486080, numpyThroughput: 3358.3, torchThroughput: 10587.4 },
  { name: 'int8 scaled of ffn prune 20% + low-rank 0.5 + recover', accuracy: 0.8657, flops: 2090496, bytes: 89024, numpyThroughput: 3266.4, torchThroughput: 9588.6 },
  { name: 'ffn low-rank 0.5 of ffn prune 30% + recover + recover 800', accuracy: 0.8743, flops: 2033920, bytes: 472560, numpyThroughput: 3677.9, torchThroughput: 11139.1 },
  { name: 'int8 of ffn low-rank 0.5 of ffn prune 30% + recover + recover 800', accuracy: 0.8742, flops: 2033920, bytes: 472560, numpyThroughput: 3681.6, torchThroughput: 11189.1 },
  { name: 'int8 scaled of ffn low-rank 0.5 of ffn prune 30% + recover + recover 800', accuracy: 0.8742, flops: 2033920, bytes: 86944, numpyThroughput: 3570.9, torchThroughput: 10142.2 },
  { name: 'ffn low-rank 0.25 of ffn prune 30% + recover + recover 800', accuracy: 0.8683, flops: 1698816, bytes: 393200, numpyThroughput: 3779.6, torchThroughput: 11663.6 },
  { name: 'int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800', accuracy: 0.8678, flops: 1698816, bytes: 393200, numpyThroughput: 3779.4, torchThroughput: 11664.2 },
  { name: 'int8 scaled of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800', accuracy: 0.8678, flops: 1698816, bytes: 76064, numpyThroughput: 3654.5, torchThroughput: 10512.7 },
]

export const choiceSynthesisRows: RuntimeRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, numpyThroughput: 2865.5, torchThroughput: 9715.8 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, numpyThroughput: 3745.3, torchThroughput: 11118.8 },
  { name: 'int8 of ffn prune 30% + recover', accuracy: 0.8691, flops: 2147072, bytes: 498160, numpyThroughput: 3344.1, torchThroughput: 11236.4 },
  { name: 'head prune 1 + ffn prune 30% + recover 800', accuracy: 0.8678, flops: 1831552, bytes: 431856, numpyThroughput: 3834.8, torchThroughput: 12722.2 },
  { name: 'int8 of head prune 1 + ffn prune 30% + recover 800', accuracy: 0.8685, flops: 1831552, bytes: 431856, numpyThroughput: 3844.0, torchThroughput: 12970.5 },
  { name: 'ffn low-rank 0.25 of ffn prune 30% + recover + recover 800', accuracy: 0.8683, flops: 1698816, bytes: 393200, numpyThroughput: 3766.2, torchThroughput: 11609.4 },
  { name: 'int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800', accuracy: 0.8678, flops: 1698816, bytes: 393200, numpyThroughput: 3760.6, torchThroughput: 11532.6 },
]

export const CHOICE_REPEAT_ROUNDS = 14

export type RepeatRow = {
  name: string
  accuracy: number
  numpyMedian: number
  numpyLow: number
  numpyHigh: number
  numpyWins: number
  torchMedian: number
  torchLow: number
  torchHigh: number
  torchWins: number
}

export type RepeatComparison = {
  name: string
  difference: number
  low: number
  high: number
  wins: number
  distinguished: boolean
}

export const choiceRepeatRows: RepeatRow[] = [
  { name: 'baseline', accuracy: 0.8744, numpyMedian: 2880.4, numpyLow: 2869.8, numpyHigh: 2909.1, numpyWins: 0, torchMedian: 9398.7, torchLow: 9184.7, torchHigh: 9751.0, torchWins: 0 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, numpyMedian: 3761.7, numpyLow: 3628.3, numpyHigh: 3798.2, numpyWins: 0, torchMedian: 10777.6, torchLow: 8710.6, torchHigh: 11163.5, torchWins: 0 },
  { name: 'int8 of ffn prune 30% + recover', accuracy: 0.8691, numpyMedian: 3758.9, numpyLow: 3739.4, numpyHigh: 3794.0, numpyWins: 0, torchMedian: 10761.3, torchLow: 10712.5, torchHigh: 11148.0, torchWins: 0 },
  { name: 'head prune 1 + ffn prune 30% + recover 800', accuracy: 0.8678, numpyMedian: 3842.3, numpyLow: 3834.8, numpyHigh: 3866.6, numpyWins: 4, torchMedian: 12601.8, torchLow: 12344.3, torchHigh: 12923.5, torchWins: 11 },
  { name: 'int8 of head prune 1 + ffn prune 30% + recover 800', accuracy: 0.8685, numpyMedian: 3850.5, numpyLow: 3834.8, numpyHigh: 3871.6, numpyWins: 10, torchMedian: 12457.6, torchLow: 12354.0, torchHigh: 12824.3, torchWins: 3 },
  { name: 'ffn low-rank 0.25 of ffn prune 30% + recover + recover 800', accuracy: 0.8683, numpyMedian: 3769.9, numpyLow: 3698.2, numpyHigh: 3806.6, numpyWins: 0, torchMedian: 11056.8, torchLow: 11004.6, torchHigh: 11504.7, torchWins: 0 },
  { name: 'int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800', accuracy: 0.8678, numpyMedian: 3766.6, numpyLow: 3746.0, numpyHigh: 3804.2, numpyWins: 0, torchMedian: 11090.5, torchLow: 11029.0, torchHigh: 11501.5, torchWins: 0 },
]

export const choiceRepeatComparisons: {
  runtime: string
  leader: string
  rows: RepeatComparison[]
}[] = [
  {
    runtime: 'NumPy',
    leader: 'int8 of head prune 1 + ffn prune 30% + recover 800',
    rows: [
      { name: 'head prune 1 + ffn prune 30% + recover 800', difference: 0.06, low: -0.02, high: 0.14, wins: 10, distinguished: false },
      { name: 'ffn low-rank 0.25 of ffn prune 30% + recover + recover 800', difference: 1.86, low: 1.69, high: 1.99, wins: 14, distinguished: true },
      { name: 'int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800', difference: 1.95, low: 1.78, high: 2.04, wins: 14, distinguished: true },
      { name: 'ffn prune 30% + recover', difference: 2.12, low: 1.98, high: 2.28, wins: 14, distinguished: true },
      { name: 'int8 of ffn prune 30% + recover', difference: 2.11, low: 2.01, high: 2.23, wins: 14, distinguished: true },
      { name: 'baseline', difference: 33.28, low: 33.14, high: 33.39, wins: 14, distinguished: true },
    ],
  },
  {
    runtime: 'PyTorch',
    leader: 'head prune 1 + ffn prune 30% + recover 800',
    rows: [
      { name: 'int8 of head prune 1 + ffn prune 30% + recover 800', difference: 0.07, low: 0.02, high: 0.23, wins: 11, distinguished: true },
      { name: 'int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800', difference: 11.96, low: 11.65, high: 12.11, wins: 14, distinguished: true },
      { name: 'ffn low-rank 0.25 of ffn prune 30% + recover + recover 800', difference: 12.05, low: 11.88, high: 12.22, wins: 14, distinguished: true },
      { name: 'ffn prune 30% + recover', difference: 15.16, low: 15.09, high: 16.39, wins: 14, distinguished: true },
      { name: 'int8 of ffn prune 30% + recover', difference: 15.24, low: 15.12, high: 15.52, wins: 14, distinguished: true },
      { name: 'baseline', difference: 32.20, low: 32.05, high: 32.30, wins: 14, distinguished: true },
    ],
  },
]

export const lowrankChoiceRows: LongerRecoveryRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, p50Ms: 23.271, throughput: 2744.3 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, p50Ms: 20.138, throughput: 3164.8, chosen: true },
  { name: 'ffn low-rank 0.5 of ffn prune 30% + recover', accuracy: 0.8614, flops: 2033920, bytes: 472560, p50Ms: 17.137, throughput: 3729.3 },
  { name: 'ffn low-rank 0.25 of ffn prune 30% + recover', accuracy: 0.8137, flops: 1698816, bytes: 393200, p50Ms: 17.450, throughput: 3659.2 },
]

export const lowrankChoiceRuntimeRows: RuntimeRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, numpyThroughput: 2526.0, torchThroughput: 8861.0 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, numpyThroughput: 3511.8, torchThroughput: 10627.7 },
  { name: 'ffn low-rank 0.5 of ffn prune 30% + recover', accuracy: 0.8614, flops: 2033920, bytes: 472560, numpyThroughput: 3413.7, torchThroughput: 10095.0 },
  { name: 'ffn low-rank 0.25 of ffn prune 30% + recover', accuracy: 0.8137, flops: 1698816, bytes: 393200, numpyThroughput: 3512.5, torchThroughput: 10363.8 },
]

export const lowrankChoiceRecoveryRows: LongerRecoveryRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, p50Ms: 22.315, throughput: 2865.9 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, p50Ms: 17.029, throughput: 3754.6, chosen: true },
  { name: 'ffn low-rank 0.5 of ffn prune 30% + recover', accuracy: 0.8614, flops: 2033920, bytes: 472560, p50Ms: 17.025, throughput: 3753.1 },
  { name: 'ffn low-rank 0.5 of ffn prune 30% + recover + recover', accuracy: 0.8630, flops: 2033920, bytes: 472560, p50Ms: 17.272, throughput: 3702.2 },
  { name: 'ffn low-rank 0.25 of ffn prune 30% + recover', accuracy: 0.8137, flops: 1698816, bytes: 393200, p50Ms: 16.712, throughput: 3825.9 },
  { name: 'ffn low-rank 0.25 of ffn prune 30% + recover + recover', accuracy: 0.8639, flops: 1698816, bytes: 393200, p50Ms: 16.724, throughput: 3820.4 },
]

export const lowrankChoiceLongerRecoveryRows: LongerRecoveryRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, p50Ms: 22.251, throughput: 2872.7 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, p50Ms: 17.109, throughput: 3727.2 },
  { name: 'ffn low-rank 0.5 of ffn prune 30% + recover', accuracy: 0.8614, flops: 2033920, bytes: 472560, p50Ms: 17.055, throughput: 3739.5 },
  { name: 'ffn low-rank 0.5 of ffn prune 30% + recover + recover', accuracy: 0.8630, flops: 2033920, bytes: 472560, p50Ms: 17.291, throughput: 3688.2 },
  { name: 'ffn low-rank 0.5 of ffn prune 30% + recover + recover 800', accuracy: 0.8743, flops: 2033920, bytes: 472560, p50Ms: 17.527, throughput: 3648.5 },
  { name: 'ffn low-rank 0.25 of ffn prune 30% + recover', accuracy: 0.8137, flops: 1698816, bytes: 393200, p50Ms: 16.700, throughput: 3826.3 },
  { name: 'ffn low-rank 0.25 of ffn prune 30% + recover + recover', accuracy: 0.8639, flops: 1698816, bytes: 393200, p50Ms: 16.873, throughput: 3789.6 },
  { name: 'ffn low-rank 0.25 of ffn prune 30% + recover + recover 800', accuracy: 0.8683, flops: 1698816, bytes: 393200, p50Ms: 17.072, throughput: 3747.7, chosen: true },
]

export const lowrankChoiceRecoveryRuntimeRows: RuntimeRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, numpyThroughput: 2890.1, torchThroughput: 9924.8 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, numpyThroughput: 3789.6, torchThroughput: 11434.0 },
  { name: 'ffn low-rank 0.5 of ffn prune 30% + recover', accuracy: 0.8614, flops: 2033920, bytes: 472560, numpyThroughput: 3805.2, torchThroughput: 11261.9 },
  { name: 'ffn low-rank 0.5 of ffn prune 30% + recover + recover', accuracy: 0.8630, flops: 2033920, bytes: 472560, numpyThroughput: 3715.6, torchThroughput: 10896.9 },
  { name: 'ffn low-rank 0.25 of ffn prune 30% + recover', accuracy: 0.8137, flops: 1698816, bytes: 393200, numpyThroughput: 3808.0, torchThroughput: 11192.5 },
  { name: 'ffn low-rank 0.25 of ffn prune 30% + recover + recover', accuracy: 0.8639, flops: 1698816, bytes: 393200, numpyThroughput: 3823.9, torchThroughput: 11526.2 },
]

export const lowrankChoiceLongerRecoveryRuntimeRows: RuntimeRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, numpyThroughput: 2873.0, torchThroughput: 9862.2 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, numpyThroughput: 3751.2, torchThroughput: 11153.8 },
  { name: 'ffn low-rank 0.5 of ffn prune 30% + recover', accuracy: 0.8614, flops: 2033920, bytes: 472560, numpyThroughput: 3770.2, torchThroughput: 11100.4 },
  { name: 'ffn low-rank 0.5 of ffn prune 30% + recover + recover', accuracy: 0.8630, flops: 2033920, bytes: 472560, numpyThroughput: 3713.7, torchThroughput: 11125.5 },
  { name: 'ffn low-rank 0.5 of ffn prune 30% + recover + recover 800', accuracy: 0.8743, flops: 2033920, bytes: 472560, numpyThroughput: 3644.1, torchThroughput: 11100.0 },
  { name: 'ffn low-rank 0.25 of ffn prune 30% + recover', accuracy: 0.8137, flops: 1698816, bytes: 393200, numpyThroughput: 3763.1, torchThroughput: 10966.0 },
  { name: 'ffn low-rank 0.25 of ffn prune 30% + recover + recover', accuracy: 0.8639, flops: 1698816, bytes: 393200, numpyThroughput: 3742.6, torchThroughput: 10956.2 },
  { name: 'ffn low-rank 0.25 of ffn prune 30% + recover + recover 800', accuracy: 0.8683, flops: 1698816, bytes: 393200, numpyThroughput: 3705.8, torchThroughput: 10953.5 },
]

export const int8RecoveredCombinationRuntimeRows: RuntimeRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, numpyThroughput: 2892.5, torchThroughput: 9790.2 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, numpyThroughput: 3761.1, torchThroughput: 11360.4 },
  { name: 'head prune 1 + ffn prune 30% + recover 800', accuracy: 0.8678, flops: 1831552, bytes: 431856, numpyThroughput: 3844.2, torchThroughput: 12649.3 },
  { name: 'int8 of head prune 1 + ffn prune 30% + recover 800', accuracy: 0.8685, flops: 1831552, bytes: 431856, numpyThroughput: 3855.6, torchThroughput: 12867.9 },
  { name: 'int8 scaled of head prune 1 + ffn prune 30% + recover 800', accuracy: 0.8685, flops: 1831552, bytes: 78496, numpyThroughput: 3707.1, torchThroughput: 11747.5 },
  { name: 'block 0 head prune 1 + block 1 ffn prune 30% + recover', accuracy: 0.8663, flops: 2154688, bytes: 504224, numpyThroughput: 3267.4, torchThroughput: 11053.6 },
  { name: 'int8 of block 0 head prune 1 + block 1 ffn prune 30% + recover', accuracy: 0.8668, flops: 2154688, bytes: 504224, numpyThroughput: 3252.5, torchThroughput: 10681.3 },
  { name: 'int8 scaled of block 0 head prune 1 + block 1 ffn prune 30% + recover', accuracy: 0.8668, flops: 2154688, bytes: 88832, numpyThroughput: 3156.1, torchThroughput: 9989.8 },
  { name: 'block 1 head prune 1 + block 1 ffn prune 30% + recover', accuracy: 0.8692, flops: 2154688, bytes: 504224, numpyThroughput: 3251.9, torchThroughput: 10785.6 },
  { name: 'int8 of block 1 head prune 1 + block 1 ffn prune 30% + recover', accuracy: 0.8690, flops: 2154688, bytes: 504224, numpyThroughput: 3279.1, torchThroughput: 11048.1 },
  { name: 'int8 scaled of block 1 head prune 1 + block 1 ffn prune 30% + recover', accuracy: 0.8690, flops: 2154688, bytes: 88832, numpyThroughput: 3186.5, torchThroughput: 10344.7 },
  { name: 'block 0 head prune 1 + block 0 ffn prune 30% + recover 800', accuracy: 0.8731, flops: 2154688, bytes: 504224, numpyThroughput: 3269.7, torchThroughput: 11159.3 },
  { name: 'int8 of block 0 head prune 1 + block 0 ffn prune 30% + recover 800', accuracy: 0.8725, flops: 2154688, bytes: 504224, numpyThroughput: 3268.2, torchThroughput: 11136.5 },
  { name: 'int8 scaled of block 0 head prune 1 + block 0 ffn prune 30% + recover 800', accuracy: 0.8725, flops: 2154688, bytes: 88832, numpyThroughput: 3167.9, torchThroughput: 10283.0 },
  { name: 'block 1 head prune 1 + block 0 ffn prune 30% + recover 800', accuracy: 0.8738, flops: 2154688, bytes: 504224, numpyThroughput: 3328.8, torchThroughput: 11033.2 },
  { name: 'int8 of block 1 head prune 1 + block 0 ffn prune 30% + recover 800', accuracy: 0.8742, flops: 2154688, bytes: 504224, numpyThroughput: 3313.9, torchThroughput: 10842.9 },
  { name: 'int8 scaled of block 1 head prune 1 + block 0 ffn prune 30% + recover 800', accuracy: 0.8742, flops: 2154688, bytes: 88832, numpyThroughput: 3209.2, torchThroughput: 9880.9 },
]

export const int8RecoveredSingleSiteRuntimeRows: RuntimeRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, numpyThroughput: 2867.4, torchThroughput: 9700.6 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, numpyThroughput: 3754.2, torchThroughput: 11262.3 },
  { name: 'block 0 ffn prune 10% + recover', accuracy: 0.8728, flops: 2425600, bytes: 564208, numpyThroughput: 2984.0, torchThroughput: 9722.3 },
  { name: 'int8 of block 0 ffn prune 10% + recover', accuracy: 0.8728, flops: 2425600, bytes: 564208, numpyThroughput: 2980.8, torchThroughput: 9956.6 },
  { name: 'int8 scaled of block 0 ffn prune 10% + recover', accuracy: 0.8728, flops: 2425600, bytes: 97440, numpyThroughput: 2937.5, torchThroughput: 9226.1 },
  { name: 'block 0 ffn prune 20% + recover', accuracy: 0.8727, flops: 2369024, bytes: 550792, numpyThroughput: 3127.9, torchThroughput: 10136.0 },
  { name: 'int8 of block 0 ffn prune 20% + recover', accuracy: 0.8727, flops: 2369024, bytes: 550792, numpyThroughput: 3128.8, torchThroughput: 10012.9 },
  { name: 'int8 scaled of block 0 ffn prune 20% + recover', accuracy: 0.8727, flops: 2369024, bytes: 95568, numpyThroughput: 3042.8, torchThroughput: 9427.2 },
  { name: 'block 0 ffn prune 30% + recover', accuracy: 0.8691, flops: 2312448, bytes: 537376, numpyThroughput: 3295.9, torchThroughput: 10395.5 },
  { name: 'int8 of block 0 ffn prune 30% + recover', accuracy: 0.8689, flops: 2312448, bytes: 537376, numpyThroughput: 3270.6, torchThroughput: 10080.5 },
  { name: 'int8 scaled of block 0 ffn prune 30% + recover', accuracy: 0.8689, flops: 2312448, bytes: 93696, numpyThroughput: 3174.9, torchThroughput: 9277.8 },
  { name: 'block 1 ffn prune 10% + recover', accuracy: 0.8721, flops: 2425600, bytes: 564208, numpyThroughput: 2981.3, torchThroughput: 9580.9 },
  { name: 'int8 of block 1 ffn prune 10% + recover', accuracy: 0.8715, flops: 2425600, bytes: 564208, numpyThroughput: 2975.4, torchThroughput: 9541.3 },
  { name: 'int8 scaled of block 1 ffn prune 10% + recover', accuracy: 0.8715, flops: 2425600, bytes: 97440, numpyThroughput: 2922.3, torchThroughput: 8904.7 },
  { name: 'block 1 ffn prune 20% + recover', accuracy: 0.8742, flops: 2369024, bytes: 550792, numpyThroughput: 3096.3, torchThroughput: 10030.2 },
  { name: 'int8 of block 1 ffn prune 20% + recover', accuracy: 0.8739, flops: 2369024, bytes: 550792, numpyThroughput: 3098.1, torchThroughput: 10053.3 },
  { name: 'int8 scaled of block 1 ffn prune 20% + recover', accuracy: 0.8739, flops: 2369024, bytes: 95568, numpyThroughput: 3040.9, torchThroughput: 9332.6 },
  { name: 'block 1 ffn prune 30% + recover', accuracy: 0.8722, flops: 2312448, bytes: 537376, numpyThroughput: 3218.5, torchThroughput: 10357.8 },
  { name: 'int8 of block 1 ffn prune 30% + recover', accuracy: 0.8720, flops: 2312448, bytes: 537376, numpyThroughput: 3235.4, torchThroughput: 10377.2 },
  { name: 'int8 scaled of block 1 ffn prune 30% + recover', accuracy: 0.8720, flops: 2312448, bytes: 93696, numpyThroughput: 3169.8, torchThroughput: 9562.4 },
  { name: 'block 1 head prune 1 + recover', accuracy: 0.8678, flops: 2320064, bytes: 543440, numpyThroughput: 2878.6, torchThroughput: 10240.5 },
  { name: 'int8 of block 1 head prune 1 + recover', accuracy: 0.8681, flops: 2320064, bytes: 543440, numpyThroughput: 2901.5, torchThroughput: 9940.7 },
  { name: 'int8 scaled of block 1 head prune 1 + recover', accuracy: 0.8681, flops: 2320064, bytes: 94304, numpyThroughput: 2842.8, torchThroughput: 9157.1 },
  { name: 'block 0 head prune 1 + recover 800', accuracy: 0.8716, flops: 2320064, bytes: 543440, numpyThroughput: 2872.3, torchThroughput: 10197.1 },
  { name: 'int8 of block 0 head prune 1 + recover 800', accuracy: 0.8719, flops: 2320064, bytes: 543440, numpyThroughput: 2850.1, torchThroughput: 9895.2 },
  { name: 'int8 scaled of block 0 head prune 1 + recover 800', accuracy: 0.8719, flops: 2320064, bytes: 94304, numpyThroughput: 2782.2, torchThroughput: 9148.6 },
  { name: 'head prune 1 + recover 800', accuracy: 0.8714, flops: 2162304, bytes: 510288, numpyThroughput: 2918.5, torchThroughput: 10909.2 },
  { name: 'int8 of head prune 1 + recover 800', accuracy: 0.8708, flops: 2162304, bytes: 510288, numpyThroughput: 2896.9, torchThroughput: 10557.8 },
  { name: 'int8 scaled of head prune 1 + recover 800', accuracy: 0.8708, flops: 2162304, bytes: 89440, numpyThroughput: 2843.4, torchThroughput: 10125.3 },
]

export const sameBlockRows: LongerRecoveryRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, p50Ms: 22.17, throughput: 2885.1 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, p50Ms: 17.009, throughput: 3761.6, chosen: true },
  { name: 'block 1 ffn prune 30%', accuracy: 0.8744, flops: 2312448, bytes: 537376, p50Ms: 19.759, throughput: 3238.3 },
  { name: 'block 1 head prune 1 + recover', accuracy: 0.8678, flops: 2320064, bytes: 543440, p50Ms: 21.842, throughput: 2929.5 },
  { name: 'block 1 head prune 1 + block 1 ffn prune 30%', accuracy: 0.8542, flops: 2154688, bytes: 504224, p50Ms: 19.466, throughput: 3286.3 },
  { name: 'block 1 head prune 1 + block 1 ffn prune 30% + recover', accuracy: 0.8692, flops: 2154688, bytes: 504224, p50Ms: 19.458, throughput: 3288.3 },
]

export const mixedSiteRows: LongerRecoveryRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, p50Ms: 22.397, throughput: 2855.6 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, p50Ms: 17.161, throughput: 3727.3, chosen: true },
  { name: 'block 1 ffn prune 30%', accuracy: 0.8744, flops: 2312448, bytes: 537376, p50Ms: 19.917, throughput: 3211.1 },
  { name: 'block 0 head prune 1 + recover', accuracy: 0.8644, flops: 2320064, bytes: 543440, p50Ms: 22.111, throughput: 2891.6 },
  { name: 'block 0 head prune 1 + block 1 ffn prune 30%', accuracy: 0.8277, flops: 2154688, bytes: 504224, p50Ms: 19.539, throughput: 3268.9 },
  { name: 'block 0 head prune 1 + block 1 ffn prune 30% + recover', accuracy: 0.8663, flops: 2154688, bytes: 504224, p50Ms: 19.623, throughput: 3257.9 },
]

export const block0HeadRecoveryRows: LongerRecoveryRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, p50Ms: 22.22, throughput: 2880.4 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, p50Ms: 16.953, throughput: 3773.2, chosen: true },
  { name: 'block 0 head prune 1 + recover', accuracy: 0.8644, flops: 2320064, bytes: 543440, p50Ms: 21.873, throughput: 2922.8 },
  { name: 'block 0 head prune 1 + recover 800', accuracy: 0.8716, flops: 2320064, bytes: 543440, p50Ms: 22.228, throughput: 2877.7 },
]

export const transformerSensitivityPairs: TransformerSensitivityPair[] = [
  { site: 'block 0 ffn', cut: '10%', plain: 0.8709, recovered: 0.8728, throughput: 3017.6, label: 'high' },
  { site: 'block 0 ffn', cut: '20%', plain: 0.864, recovered: 0.8727, throughput: 3139.4, label: 'medium' },
  { site: 'block 0 ffn', cut: '30%', plain: 0.8529, recovered: 0.8691, throughput: 3281.8, label: 'medium' },
  { site: 'block 1 ffn', cut: '10%', plain: 0.8748, recovered: 0.8721, throughput: 3018.8, label: 'high' },
  { site: 'block 1 ffn', cut: '20%', plain: 0.8747, recovered: 0.8742, throughput: 3109.3, label: 'high' },
  { site: 'block 1 ffn', cut: '30%', plain: 0.8744, recovered: 0.8722, throughput: 3233.6, label: 'high' },
  { site: 'block 0 heads', cut: 'drop 1', plain: 0.8275, recovered: 0.8644, throughput: 2873.4, label: 'low' },
  { site: 'block 1 heads', cut: 'drop 1', plain: 0.8516, recovered: 0.8678, throughput: 2917.4, label: 'medium' },
]

export const transformerSensitivityRuntimeRows: TransformerSensitivityRuntimeRow[] = [
  { name: 'baseline', accuracy: 0.8744, numpyThroughput: 2894.0, torchThroughput: 9663.0, numpyLabel: '', torchLabel: '' },
  { name: 'block 0 ffn prune 10%', accuracy: 0.8709, numpyThroughput: 2970.0, torchThroughput: 10017.9, numpyLabel: 'high', torchLabel: 'high' },
  { name: 'block 0 ffn prune 10% + recover', accuracy: 0.8728, numpyThroughput: 3035.1, torchThroughput: 10003.5, numpyLabel: 'high', torchLabel: 'high' },
  { name: 'block 0 ffn prune 20%', accuracy: 0.8640, numpyThroughput: 3121.9, torchThroughput: 9952.3, numpyLabel: 'medium', torchLabel: 'medium' },
  { name: 'block 0 ffn prune 20% + recover', accuracy: 0.8727, numpyThroughput: 3151.3, torchThroughput: 10302.3, numpyLabel: 'medium', torchLabel: 'medium' },
  { name: 'block 0 ffn prune 30%', accuracy: 0.8529, numpyThroughput: 3295.9, torchThroughput: 10388.2, numpyLabel: 'medium', torchLabel: 'medium' },
  { name: 'block 0 ffn prune 30% + recover', accuracy: 0.8691, numpyThroughput: 3292.8, torchThroughput: 10398.6, numpyLabel: 'medium', torchLabel: 'medium' },
  { name: 'block 1 ffn prune 10%', accuracy: 0.8748, numpyThroughput: 2974.3, torchThroughput: 9956.4, numpyLabel: 'high', torchLabel: 'high' },
  { name: 'block 1 ffn prune 10% + recover', accuracy: 0.8721, numpyThroughput: 2991.9, torchThroughput: 9810.3, numpyLabel: 'high', torchLabel: 'high' },
  { name: 'block 1 ffn prune 20%', accuracy: 0.8747, numpyThroughput: 3088.9, torchThroughput: 10195.9, numpyLabel: 'high', torchLabel: 'high' },
  { name: 'block 1 ffn prune 20% + recover', accuracy: 0.8742, numpyThroughput: 3123.0, torchThroughput: 10321.6, numpyLabel: 'high', torchLabel: 'high' },
  { name: 'block 1 ffn prune 30%', accuracy: 0.8744, numpyThroughput: 3227.0, torchThroughput: 10293.4, numpyLabel: 'high', torchLabel: 'high' },
  { name: 'block 1 ffn prune 30% + recover', accuracy: 0.8722, numpyThroughput: 3241.1, torchThroughput: 10551.1, numpyLabel: 'high', torchLabel: 'high' },
  { name: 'block 0 head prune 1', accuracy: 0.8275, numpyThroughput: 2907.7, torchThroughput: 10006.3, numpyLabel: 'low', torchLabel: 'low' },
  { name: 'block 0 head prune 1 + recover', accuracy: 0.8644, numpyThroughput: 2883.4, torchThroughput: 10191.4, numpyLabel: 'low', torchLabel: 'low' },
  { name: 'block 1 head prune 1', accuracy: 0.8516, numpyThroughput: 2896.4, torchThroughput: 10150.6, numpyLabel: 'medium', torchLabel: 'medium' },
  { name: 'block 1 head prune 1 + recover', accuracy: 0.8678, numpyThroughput: 2926.2, torchThroughput: 10231.5, numpyLabel: 'medium', torchLabel: 'medium' },
]

export const combinationLongerRecoveryRuntimeRows: TransformerRuntimeRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, numpyThroughput: 2861.2, torchThroughput: 9629.5 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, numpyThroughput: 3741.2, torchThroughput: 11038.5 },
  { name: 'block 0 head prune 1 + block 0 ffn prune 30% + recover', accuracy: 0.8648, flops: 2154688, bytes: 504224, numpyThroughput: 3318.5, torchThroughput: 11260.0 },
  { name: 'block 0 head prune 1 + block 0 ffn prune 30% + recover 800', accuracy: 0.8731, flops: 2154688, bytes: 504224, numpyThroughput: 3241.7, torchThroughput: 11019.1 },
  { name: 'block 1 head prune 1 + block 0 ffn prune 30% + recover', accuracy: 0.8642, flops: 2154688, bytes: 504224, numpyThroughput: 3349.0, torchThroughput: 11383.5 },
  { name: 'block 1 head prune 1 + block 0 ffn prune 30% + recover 800', accuracy: 0.8738, flops: 2154688, bytes: 504224, numpyThroughput: 3293.9, torchThroughput: 10854.7 },
]

export const block1HeadBlock0FfnRuntimeRows: TransformerRuntimeRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, numpyThroughput: 2867.7, torchThroughput: 9734.5 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, numpyThroughput: 3693.0, torchThroughput: 10929.2 },
  { name: 'block 0 ffn prune 30%', accuracy: 0.8529, flops: 2312448, bytes: 537376, numpyThroughput: 3273.3, torchThroughput: 10557.5 },
  { name: 'block 1 head prune 1 + recover', accuracy: 0.8678, flops: 2320064, bytes: 543440, numpyThroughput: 2896.1, torchThroughput: 10098.2 },
  { name: 'block 1 head prune 1 + block 0 ffn prune 30%', accuracy: 0.8326, flops: 2154688, bytes: 504224, numpyThroughput: 3204.4, torchThroughput: 10605.4 },
  { name: 'block 1 head prune 1 + block 0 ffn prune 30% + recover', accuracy: 0.8642, flops: 2154688, bytes: 504224, numpyThroughput: 3310.3, torchThroughput: 11026.9 },
]

export const block0SameBlockRuntimeRows: TransformerRuntimeRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, numpyThroughput: 2904.2, torchThroughput: 10120.5 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, numpyThroughput: 3775.7, torchThroughput: 11228.2 },
  { name: 'block 0 ffn prune 30%', accuracy: 0.8529, flops: 2312448, bytes: 537376, numpyThroughput: 3254.3, torchThroughput: 10064.5 },
  { name: 'block 0 head prune 1 + recover', accuracy: 0.8644, flops: 2320064, bytes: 543440, numpyThroughput: 2894.4, torchThroughput: 10015.5 },
  { name: 'block 0 head prune 1 + block 0 ffn prune 30%', accuracy: 0.8079, flops: 2154688, bytes: 504224, numpyThroughput: 3376.3, torchThroughput: 11074.5 },
  { name: 'block 0 head prune 1 + block 0 ffn prune 30% + recover', accuracy: 0.8648, flops: 2154688, bytes: 504224, numpyThroughput: 3335.2, torchThroughput: 11209.3 },
]

export const sameBlockRuntimeRows: TransformerRuntimeRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, numpyThroughput: 2904.8, torchThroughput: 9768.6 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, numpyThroughput: 3739.9, torchThroughput: 10991.7 },
  { name: 'block 1 ffn prune 30%', accuracy: 0.8744, flops: 2312448, bytes: 537376, numpyThroughput: 3242.8, torchThroughput: 10437.2 },
  { name: 'block 1 head prune 1 + recover', accuracy: 0.8678, flops: 2320064, bytes: 543440, numpyThroughput: 2935.1, torchThroughput: 10133.9 },
  { name: 'block 1 head prune 1 + block 1 ffn prune 30%', accuracy: 0.8542, flops: 2154688, bytes: 504224, numpyThroughput: 3294.9, torchThroughput: 10836.4 },
  { name: 'block 1 head prune 1 + block 1 ffn prune 30% + recover', accuracy: 0.8692, flops: 2154688, bytes: 504224, numpyThroughput: 3272.9, torchThroughput: 10613.1 },
]

export const mixedSiteRuntimeRows: TransformerRuntimeRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, numpyThroughput: 2873.7, torchThroughput: 9718.2 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, numpyThroughput: 3748.6, torchThroughput: 11012.8 },
  { name: 'block 1 ffn prune 30%', accuracy: 0.8744, flops: 2312448, bytes: 537376, numpyThroughput: 3213.5, torchThroughput: 10651.1 },
  { name: 'block 0 head prune 1 + recover', accuracy: 0.8644, flops: 2320064, bytes: 543440, numpyThroughput: 2906.6, torchThroughput: 10593.9 },
  { name: 'block 0 head prune 1 + block 1 ffn prune 30%', accuracy: 0.8277, flops: 2154688, bytes: 504224, numpyThroughput: 3288.1, torchThroughput: 11364.4 },
  { name: 'block 0 head prune 1 + block 1 ffn prune 30% + recover', accuracy: 0.8663, flops: 2154688, bytes: 504224, numpyThroughput: 3200.3, torchThroughput: 10677.4 },
]

export const block0HeadRecoveryRuntimeRows: TransformerRuntimeRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, numpyThroughput: 2886.8, torchThroughput: 9757.0 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, numpyThroughput: 3760.5, torchThroughput: 11090.1 },
  { name: 'block 0 head prune 1 + recover', accuracy: 0.8644, flops: 2320064, bytes: 543440, numpyThroughput: 2912.2, torchThroughput: 10402.1 },
  { name: 'block 0 head prune 1 + recover 800', accuracy: 0.8716, flops: 2320064, bytes: 543440, numpyThroughput: 2849.5, torchThroughput: 10056.3 },
]

export const longerRecoveryRuntimeRows: TransformerRuntimeRow[] = [
  { name: 'baseline', accuracy: 0.8744, flops: 2477824, bytes: 576592, numpyThroughput: 2866.6, torchThroughput: 9902.7 },
  { name: 'ffn prune 30% + recover', accuracy: 0.8688, flops: 2147072, bytes: 498160, numpyThroughput: 3737.8, torchThroughput: 11352.7 },
  { name: 'head prune 1 + recover', accuracy: 0.8626, flops: 2162304, bytes: 510288, numpyThroughput: 2956.6, torchThroughput: 11260.9 },
  { name: 'head prune 1 + recover 800', accuracy: 0.8714, flops: 2162304, bytes: 510288, numpyThroughput: 2913.5, torchThroughput: 11221.6 },
  { name: 'head prune 1 + ffn prune 30% + recover', accuracy: 0.8626, flops: 1831552, bytes: 431856, numpyThroughput: 3871.5, torchThroughput: 13244.1 },
  { name: 'head prune 1 + ffn prune 30% + recover 800', accuracy: 0.8678, flops: 1831552, bytes: 431856, numpyThroughput: 3823.1, torchThroughput: 12874.7 },
]
