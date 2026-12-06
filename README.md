# CAV-MAE Joint STP-8

KS50 强度 5 的全维 STP-8 基准。音视频各保留 3 个 768 维 prompt token，联合搜索 4608 维。每个损坏开始时独立初始化，批内共享 prompt，批间继承上一批选中的 prompt。

每批用原始视图的平均预测熵做 8 轮正负方向搜索，最后用最优 prompt 对弱增强视图做一次推理，两视图取概率均值。每批共 18 次模型前向。历史完整评估准确率为音频 71.2422%、视频 61.3139%。

## 代码

- `stp.py` 包含 prompt 初始化、搜索和双视图融合。
- `run_stp.py` 加载权重，运行评估并输出 JSON。
- `models/` 和 `dataloader.py` 沿用历史实验的 CAV-MAE 和数据加载代码。

## 运行

使用原实验的 `adapgc` 环境，依赖版本列在 `requirements.txt`。历史运行使用 PyTorch 2.9.1 和 CUDA 12.8。将 `--checkpoint` 和 `--manifest-root` 指向实际可读的位置。

```bash
python run_stp.py \
  --corruption-modality audio \
  --checkpoint /mnt/data2/yaq/cav_mae_ks50.pth \
  --manifest-root /mnt/data2/yaq/cavmae-accuracy-tta/metadata/ks50 \
  --output-json results/audio.json
```

视频评估用 `--corruption-modality video` 和 `--output-json results/video.json`。程序按 `<manifest-root>/<模态>/<损坏>/severity_5.json` 读取索引，默认读取根目录中的 `class_labels_indices_ks50.csv`。可用 `--label-csv` 指定其他位置。索引内的音频和视频路径也需可读。

快速检查时添加 `--corruptions gaussian_noise --max-batches 1 --num-workers 0`，并为检查结果指定独立的输出文件。

## 相似度继承

在上述命令中添加 `--method similarity_transfer`，并指定独立的输出文件。每个样本用冻结参考 prompt 提取融合特征，以 `softmax(cosine / 0.07)` 加权上一批的最终 prompt，然后按自己的预测熵做 8 轮搜索。首批逐样本初始化。每种损坏开始时重置历史。

参考特征额外占 1 次前向，因此相似度继承每批共 19 次前向。默认方法仍是 `stp8_ensemble`。

## 模态内共享增量

在运行命令中添加 `--method shared_increment`，并指定独立的输出文件。每模态保留 3 个不同的初始 token，在 CMA 边界变换前给同一模态的三个 token 加同一个 768 维增量。每轮直接为音频和视频各采样一个独立的 768 维标准高斯方向。联合搜索 1536 维，每批 18 次前向。

## 3×3 STP-8

在运行命令中选择下面的 `--method`，并为每个方法和损坏模态指定独立的 `--output-json`。

| 方法 | 搜索维数 | 历史 KS50 音频准确率 | 历史 KS50 视频准确率 |
|---|---:|---:|---:|
| `stp8_grid3_full` | 4608 | 71.24% | 61.58% |
| `stp8_grid3_shared` | 1536 | 72.14% | 61.96% |

表中是历史完整评估的双视图融合准确率。共享增量组的历史结果对应旧采样方式，即先对全维方向按 token 平均，再匹配该模态原全维方向的范数。直接采样版的完整 KS50 准确率待复跑。

两种方法每轮允许音频和视频分别选减一步、保持当前 prompt 或加一步。当前组合的预测与熵直接复用，另外八个组合使用缓存的单模态编码做融合与分类。仅当原视图的批平均预测熵严格下降时才接受更新。八轮后，使用最终 prompt 计算增强视图，并与缓存的原视图取概率均值。

共享增量版每轮直接为音频和视频各采一个独立的 768 维标准高斯方向，在 CMA 边界变换前将每个方向广播到对应模态的三个 token。音频和视频各自选择更新符号。

两种 3×3 方法每批各做 18 次音频和视频编码、66 次融合与分类。JSON 分别报告编码和融合次数。
