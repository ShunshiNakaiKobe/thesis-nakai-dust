# HANDOVER（引き継ぎ資料）

## 1. 研究概要

**研究題目**: 流れのあるプラズマにおける帯電微粒子間の力学的相互作用に関する粒子シミュレーション研究

プラズマ流中で同符号に帯電したダスト微粒子が整列・凝集するパラドックスを、PIC シミュレーション（EMSES）と動的帯電モデルを組み合わせた 2 段階計算で解明した。

### 主要な知見

1. **非線形レンズ効果**: 下流側粒子の負電荷がイオンを再集束させ、線形近似を超える復元力を生む（捕捉ポテンシャルの深化）。
2. **帯電遅延によるヒステリシス不安定化**: 小さい粒子では帯電の応答遅れにより位置–電荷間にヒステリシスが発生し、振動のたびにエネルギーを獲得して脱出する。安定性は粒子サイズ（質量/静電容量比）に強く依存する。

---

## 2. 計算パイプライン

```mermaid
flowchart LR
    A["Step 1<br>EMSES PIC<br>(Fortran/MPI)"] --> B["preprocess_fields.py<br>場の対称化・電場計算"]
    B --> C["create_input.py<br>JSON条件ファイル生成"]
    C --> D["Step 2<br>unified_sim.py<br>(速度ベルレ + OML帯電)"]
    D --> E["analysis/*.py<br>可視化・解析"]
```

### Step 1: プラズマ環境計算（EMSES）

- **目的**: 上流側固定粒子が作る静的イオンウェイク場を計算
- **設定**: `src/emses_setup/plasma.inp`
- **実行**: `sbatch src/emses_setup/job.sh`（112 MPI プロセス）
- **主要条件**: Mach 3.0、グリッド 256×1×63、Te=13eV / Ti=1eV、n₀=10⁸ m⁻³

### Step 2: 微粒子挙動・帯電計算

- **目的**: EMSES で得られた場を背景として下流側粒子の運動と帯電を同時に解く
- **コード**: `src/unified_simulation/unified_sim.py`（SciPy版）または `unified_sim_numba.py`（Numba版）
- **手法**: 速度ベルレ法 ＋ OML 動的帯電モデル（deterministic / stochastic / fixed）
- **実行**: `python3 unified_sim.py <input.json>`

詳細な実行手順・パラメータは **`src/README.md`** を参照。

---

## 3. ファイル・データ所在

| 項目 | パス | 備考 |
|---|---|---|
| **EMSES 実行結果**（HDF5） | `/LARGE0/gr20001/b37588/ionwake_2D/M3.0/M3.0_1par_long/` | 約40MB/ファイル ×多数 |
| 前処理済み場データ | `.../unified_simulation/data/fields.npz` | 上記から生成 |
| 微粒子シミュレーション結果 | `.../unified_simulation/results/` | `.npz` 形式 |
| プロダクション結果 | `.../unified_simulation/production/results/` | 大量のパラメータスイープ結果 |
| 本リポジトリのコード | `src/` | コアコードのコピー |

> [!IMPORTANT]
> EMSES の HDF5 出力（数十 GB）と微粒子計算の結果ファイル群は容量が大きいため、本リポジトリには含めていない。元データは上記パスに存在する。

---

## 4. 環境構築

### EMSES（Step 1）
- スーパーコンピュータ上で Fortran + MPI でビルド済みの `mpiemses3D` バイナリを使用
- バイナリ所在: `/LARGE0/gr20001/b37588/ionwake_2D/M3.0/M3.0_1par_long/mpiemses3D`

### Python 環境（Step 2 + 解析）

```bash
# 必須パッケージ
pip install numpy scipy matplotlib

# オプション（高速化・EMSES読み込み）
pip install numba
pip install emout   # EMSES 出力読み込み（preprocess_fields.py で使用）
```

実行時の Python 環境: `/home/b/b37588/anaconda3/`

---

## 5. 再現手順（クイックスタート）

```bash
# 1. EMSES 出力が既にある場合、前処理を実行
cd /LARGE0/gr20001/b37588/ionwake_2D/M3.0/M3.0_1par_long/unified_simulation
python3 preprocess_fields.py
# → data/fields.npz が生成される

# 2. 入力ファイルを作成（例: r=5μm, deterministic帯電, 5000秒）
python3 create_input.py --filename inputs/example.json \
                        --z 15.5 --mode deterministic --duration 5000.0

# 3. シミュレーション実行
python3 unified_sim.py inputs/example.json
# → results/example.npz が出力される

# 4. 可視化（例）
cd production
python3 plot_r5_time_series_final.py
```

---

## 6. 論文中の主要な図に対応するスクリプト

| 図の内容 | スクリプト |
|---|---|
| 粒子軌道（r=5μm, 最初の50秒） | `analysis/animate_r5_behavior.py` |
| 粒子軌道（r=5μm, 最後の50秒） | `analysis/animate_r5_last50s.py` |
| 粒子軌道（r=10μm） | `analysis/produce_r10_animations.py` |
| 時間発展（r=5μm） | `analysis/plot_r5_time_series_final.py` |
| 時間発展（r=10μm） | `analysis/plot_r10_time_series_final.py` |
| OML 電流解析 | `analysis/plot_currents_analysis.py` |
| 平衡点解析 | `analysis/plot_equilibrium_point.py` |
| イオン速度異方性確認 | `analysis/check_velocity_anisotropy.py` |
| 初期電荷の検証 | `analysis/verify_initial_charge.py` |

---

## 7. 既知の注意事項

1. **`preprocess_fields.py` は `emout` パッケージが必要**。EMSES 出力を直接読む場合にのみ必要。一度 `fields.npz` を生成すれば以降は不要。
2. **Numba 版 (`unified_sim_numba.py`)** は物理定数をファイル内にハードコードしている。パラメータ変更時は `constants.py` と両方を更新すること。
3. **2 次元計算**: 本コードは 2D（x-z 平面）での計算を前提としている。EMSES 設定も ny=1 の準 2D。
4. **境界条件**: 粒子がグリッド外に出ると「脱出（escaped）」として計算終了する。
5. **乱数シード**: `stochastic` モードでは結果が乱数シードに依存する。再現性のため入力 JSON にシードを記録している。

---

## 8. 今後の発展可能性

- 3 次元への拡張（EMSES の ny > 1 設定）
- 複数粒子（N≥2）間の動的相互作用
- イオン流 Mach 数の系統的パラメータスイープ
- 実験データとの定量比較

---

## 9. 連絡先

研究に関する質問は、指導教員または本人に連絡のこと。
