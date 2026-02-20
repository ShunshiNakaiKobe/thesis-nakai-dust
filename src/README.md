# ソースコード (`src/`)

本ディレクトリには、論文で使用したシミュレーション・解析コード一式を格納している。

## ディレクトリ構成

```
src/
├─ README.md                  # 本ファイル
├─ emses_setup/               # EMSES PIC シミュレーション設定
│   ├─ plasma.inp             # EMSES 入力パラメータファイル
│   └─ job.sh                 # Slurm ジョブスクリプト（EMSES 実行用）
├─ unified_simulation/        # 微粒子挙動・帯電計算コード（メイン）
│   ├─ unified_sim.py         # メインシミュレータ（SciPy版）
│   ├─ unified_sim_numba.py   # メインシミュレータ（Numba 高速化版）
│   ├─ preprocess_fields.py   # EMSES 出力→場データ前処理
│   ├─ create_input.py        # 入力JSONファイル生成ツール
│   ├─ run_unified.sh         # Slurm ジョブスクリプト（微粒子計算用）
│   ├─ run_production_long.sh # 長時間プロダクション用ジョブスクリプト
│   └─ utils/
│       └─ constants.py       # 物理定数・プラズマパラメータ定義
└─ analysis/                  # 解析・可視化スクリプト
    ├─ plot_currents_analysis.py
    ├─ animate_r5_behavior.py
    ├─ animate_r5_last50s.py
    ├─ produce_r10_animations.py
    ├─ verify_initial_charge.py
    ├─ check_velocity_anisotropy.py
    ├─ plot_r5_short.py
    ├─ plot_r5_time_series_final.py
    ├─ plot_r10_time_series_final.py
    ├─ visualize_production.py
    ├─ plot_equilibrium_point.py
    └─ generate_phase33_inputs.py
```

---

## 計算パイプライン概要

本研究の計算は **2段階** で構成される。

### Step 1: プラズマ環境計算（EMSES PIC シミュレーション）

上流側固定粒子が作る静的なイオンウェイク電位・密度場を計算する。

- **コード**: EMSES（3次元電磁PICコード、Fortran + MPI）
- **設定ファイル**: `emses_setup/plasma.inp`
- **実行スクリプト**: `emses_setup/job.sh`
- **実行環境**: スーパーコンピュータ（112 MPI プロセス）
- **出力**: HDF5 ファイル群（`phisp00_0000.h5`, `nd1p00_0000.h5`, `nd2p00_0000.h5` 等）

#### 主要パラメータ（`plasma.inp`）

| パラメータ | 値 | 説明 |
|---|---|---|
| グリッドサイズ | 256 × 1 × 63 | 2次元（x-z 平面） |
| グリッド間隔 `dx` | 0.5 m（正規化） | `!!key dx=[0.5]` |
| 時間ステップ `dt` | 0.01 | |
| ステップ数 `nstep` | 150,000 | |
| 粒子種数 | 2（電子・イオン） | |
| 固定帯電粒子位置 | (128, 0.5, 31) | グリッド座標 |
| 固定粒子電荷 `qtch` | -354.1128 e | |
| イオン流 Mach 数 | 3.0 | `vdri(2) = 0.3536` |

### Step 2: 微粒子挙動・帯電計算（Pythonコード）

EMSES で得られた場データを背景場として、下流側ダスト粒子の運動方程式と帯電方程式を連立して解く。

- **コード**: `unified_simulation/unified_sim.py`（SciPy版）または `unified_sim_numba.py`（Numba版）
- **手法**:
  - **運動**: 速度ベルレ法（Velocity Verlet）
  - **帯電**: OML 理論に基づく動的帯電モデル（deterministic / stochastic / fixed の3モード）
  - **場の補間**: バイリニア補間（SciPy `RegularGridInterpolator` または Numba独自実装）
  - **クーロン力**: 2次元線電荷モデル

---

## 依存ライブラリ

### EMSES 実行環境
- Fortran コンパイラ（MPI 対応）
- EMSES ソースコード

### Python 環境（微粒子計算・解析）
```
numpy
scipy
matplotlib
numba          # unified_sim_numba.py 使用時のみ
emout          # EMSES 出力読み込み（preprocess_fields.py で使用）
```

---

## 実行手順

### 1. EMSES シミュレーション実行

```bash
cd <EMSES計算ディレクトリ>
# plasma.inp, mpiemses3D を配置
sbatch job.sh
```

出力の HDF5 ファイル群が生成される。

### 2. 場データの前処理（対称化・電場計算）

EMSES 出力から電位・密度場を読み込み、z 方向に対称化し、電場を計算する。

```bash
cd unified_simulation/
python3 preprocess_fields.py
```

出力: `data/fields.npz`（対称化済み電位・密度・電場マップ）

### 3. 入力ファイル生成

シミュレーション条件（粒子パラメータ、計算時間、帯電モード等）を JSON ファイルとして生成する。

```bash
python3 create_input.py --filename inputs/test_case.json \
                        --z 15.5 \
                        --mode deterministic \
                        --duration 200.0
```

#### 入力 JSON の構造

```json
{
    "case_name": "test_case",
    "particle": {
        "mass": 8.38e-21,
        "radius": 1e-7,
        "q_init": 0.0,
        "pos_init": [70.0, 15.5],
        "vel_init": [0.0, 0.0]
    },
    "simulation": {
        "dt": 1e-4,
        "duration": 200.0,
        "charge_mode": "deterministic",
        "seed": 12345,
        "output_skip": 1000
    },
    "physics": {
        "include_coulomb": true
    }
}
```

| パラメータ | 説明 |
|---|---|
| `mass` | 粒子質量 [kg] |
| `radius` | 粒子半径 [m] |
| `q_init` | 初期電荷 [C]（`"equilibrium"` で OML 平衡値を自動計算） |
| `pos_init` | 初期位置 `[x, z]` [m]（EMSES グリッド座標 × DX） |
| `vel_init` | 初期速度 `[vx, vz]` [m/s] |
| `dt` | 時間刻み [s] |
| `duration` | 計算時間 [s] |
| `charge_mode` | `"fixed"` / `"deterministic"` / `"stochastic"` |
| `output_skip` | 出力間引きステップ数 |
| `include_coulomb` | 上流側粒子のクーロン力を含むか |

### 4. シミュレーション実行

```bash
# ローカル実行
python3 unified_sim.py inputs/test_case.json

# Slurm バッチ実行（複数ケース同時）
sbatch --array=0-N run_unified.sh
```

出力: `results/<case_name>.npz`

### 5. 結果の解析・可視化

`analysis/` ディレクトリのスクリプトを使用する。例:

```bash
# 粒子半径 r=5μm の時間発展プロット
python3 analysis/plot_r5_time_series_final.py

# アニメーション生成
python3 analysis/animate_r5_behavior.py
```

---

## 物理定数・パラメータ（`utils/constants.py`）

| 定数 | 値 | 説明 |
|---|---|---|
| `n0` | 1.0 × 10⁸ m⁻³ | プラズマ密度 |
| `Te_eV` | 13.0 eV | 電子温度 |
| `Ti_eV` | 1.0 eV | イオン温度 |
| `DX` | 0.5 m | グリッド間隔 |
| `FIXED_CHARGE_DENSITY` | −8.01 × 10⁻¹⁰ C/m | 上流側固定粒子の線電荷密度 |
| `FIXED_POS_GRID` | (128, 31) | 固定粒子グリッド位置 |
| `RADIUS`（デフォルト） | 0.1 μm | 下流側粒子半径 |

---

## 帯電モデル

3 種類の帯電モードを選択可能：

1. **`fixed`**: 初期電荷固定（OML 平衡値で固定、時間変化なし）
2. **`deterministic`**: OML 電流バランスに基づく連続的な帯電更新（dq/dt = Ie + Ii）
3. **`stochastic`**: ポアソン統計に基づく離散的帯電ゆらぎ（モンテカルロ法）

---

## 元のコード所在

本ディレクトリのファイルは以下の場所からコピーしたものである：

```
/LARGE0/gr20001/b37588/ionwake_2D/M3.0/M3.0_1par_long/
├─ plasma.inp, job.sh                        → emses_setup/
├─ unified_simulation/
│   ├─ unified_sim.py                        → unified_simulation/
│   ├─ preprocess_fields.py                  → unified_simulation/
│   ├─ create_input.py                       → unified_simulation/
│   ├─ run_unified.sh, run_production_long.sh → unified_simulation/
│   ├─ utils/constants.py                    → unified_simulation/utils/
│   └─ production/*.py                       → analysis/
└─ unified_sim_numba.py                      → unified_simulation/
```
