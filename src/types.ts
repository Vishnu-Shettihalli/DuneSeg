/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

export interface SegmentationClass {
  id: string;
  name: string;
  color: string;
  description: string;
  frequency: number; // percentage in training data
  iou: number;      // per-class IoU score
}

export const SEGMENTATION_CLASSES: SegmentationClass[] = [
  { id: 'sky', name: 'Sky', color: '#0ea5e9', description: 'Clear or cloudy sky regions', frequency: 22.4, iou: 0.94 },
  { id: 'sand', name: 'Sand/Dune', color: '#f59e0b', description: 'Loose desert sand and dunes', frequency: 31.2, iou: 0.88 },
  { id: 'rock', name: 'Rock', color: '#a8a29e', description: 'Exposed bedrock and large boulders', frequency: 12.8, iou: 0.76 },
  { id: 'vegetation', name: 'Vegetation', color: '#10b981', description: 'Hardy desert shrubs and cacti', frequency: 14.5, iou: 0.62 },
  { id: 'shadow', name: 'Shadow', color: '#111827', description: 'Dark areas cast by objects', frequency: 18.1, iou: 0.82 },
  { id: 'debris', name: 'Debris', color: '#4b5563', description: 'Fine stones and gravel', frequency: 1.0, iou: 0.45 },
];

export interface Metric {
  label: string;
  value: string | number;
  change?: number; // percentage
  trend: 'up' | 'down' | 'neutral';
}

export interface TrainingLog {
  epoch: number;
  loss: number;
  valLoss: number;
  iou: number;
  valIou: number;
}
