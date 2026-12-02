import { describe, expect, test } from 'bun:test';
import { formatVolume } from './utils';

describe('formatVolume', () => {
  test('1 亿按 1e8 换算', () => {
    expect(formatVolume(100_000_000)).toBe('1.00亿');
    expect(formatVolume(2_000_000_000)).toBe('20.00亿');
    expect(formatVolume(550_000_000)).toBe('5.50亿');
  });

  test('不足 1 亿按万显示', () => {
    expect(formatVolume(99_990_000)).toBe('9999.00万');
    expect(formatVolume(12_345)).toBe('1.23万');
  });

  test('不足 1 万原样显示', () => {
    expect(formatVolume(9_999)).toBe('9999');
  });
});
