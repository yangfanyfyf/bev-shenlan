# DETR 项目 TODO 清单

本文档整理了项目中所有的 `TODO` 和 `FIXME` 注释，按照优先级和功能模块分类。

---

## 📋 总览

| 类别 | 数量 | 优先级 |
|------|------|--------|
| Transformer 实现 | 8 | 🔴 高 |
| 损失函数优化 | 3 | 🟡 中 |
| 工具函数改进 | 3 | 🟢 低 |
| 数据处理 | 2 | 🟢 低 |

---

## 🔴 高优先级：Transformer 核心实现

这些 TODO 是项目的核心，需要参考 DETR 论文 **Section A.3** 和 **Fig.10** 完成实现。

### 1. Transformer 主模型

**文件**: `models/transformer.py:48`

```python
def forward(self, src, mask, query_embed, pos_embed):
    # TODO: 实现 Transformer 模型的前向传播逻辑
    # 1. 将输入展平，将形状从 (bs, c, h, w) 变为 (hw, bs, c)
    # 2. 初始化需要预测的目标 query embedding
    # 3. 使用编码器处理输入序列，得到具有全局相关性（增强后）的特征表示
    # 4. 使用解码器处理目标张量和编码器的输出，得到 output embedding
    # 5. 对输出结果进行形状变换，并返回
    pass
```

**输入形状**:
- `src`: (bs, c, h, w) - backbone 输出的特征图
- `mask`: (bs, h, w) - padding 掩码
- `query_embed`: (100, 256) - query 嵌入
- `pos_embed`: (bs, c, h, w) - 位置编码

**输出形状**:
- decoder 输出: [1, bs, 100, 256]
- encoder 输出: [bs, 256, H, W]

---

### 2. Transformer 编码器

**文件**: `models/transformer.py:75`

```python
def forward(self, src, mask=None, src_key_padding_mask=None, pos=None):
    # TODO: 实现 Transformer 编码器的前向传播逻辑
    # 1. 遍历 $num_layers 层 TransformerEncoderLayer
    # 2. Layer Norm
    # 3. 得到最终编码器的输出
    pass
```

---

### 3. Transformer 解码器

**文件**: `models/transformer.py:102`

```python
def forward(self, tgt, memory, tgt_mask=None, memory_mask=None, 
            tgt_key_padding_mask=None, memory_key_padding_mask=None, 
            pos=None, query_pos=None):
    # TODO: 实现 Transformer 解码器的前向传播逻辑
    # 1. 遍历 $num_layers 层 TransformerDecoderLayer，处理 return_intermediate 为 True 的情况
    # 2. 应用最终的归一化层 Layer Norm
    # 3. 如果设置了返回中间结果，则将它们堆叠起来返回；否则，返回最终输出
    pass
```

---

### 4. Transformer 编码器层

**文件**: `models/transformer.py:145, 160`

```python
# Post-LN 版本
def forward_post(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
    # TODO: 实现 Transformer 编码器层的前向传播逻辑（参考DETR论文中Section A.3 & Fig.10）
    pass

# Pre-LN 版本
def forward_pre(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
    # TODO: 实现 Transformer 编码器层的前向传播逻辑（参考DETR论文中Section A.3 & Fig.10）
    pass
```

**输入说明**:
- `src`: [494, bs, 256] - backbone 输入下采样 32 倍后压缩维度到 256 的特征图
- `src_mask`: None - Transformer 中用来"防作弊"
- `src_key_padding_mask`: [bs, 494] - 记录特征图中哪些是 padding 部分
- `pos`: [494, bs, 256] - 位置编码

---

### 5. Transformer 解码器层

**文件**: `models/transformer.py:216, 237`

```python
# Post-LN 版本
def forward_post(self, tgt, memory, tgt_mask=None, memory_mask=None,
                 tgt_key_padding_mask=None, memory_key_padding_mask=None,
                 pos=None, query_pos=None):
    # TODO: 实现 Transformer 解码器层的前向传播逻辑（参考DETR论文中Section A.3 & Fig.10）
    pass

# Pre-LN 版本
def forward_pre(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None,
                pos=None, query_pos=None):
    # TODO: 实现 Transformer 解码器层的前向传播逻辑（参考DETR论文中Section A.3 & Fig.10）
    pass
```

**输入说明**:
- `tgt`: 需要预测的目标 query embedding
- `memory`: [h*w, bs, 256] - Encoder 的输出
- `memory_key_padding_mask`: [bs, h*w] - 记录 Encoder 输出的 padding 位置
- `pos`: [h*w, bs, 256] - encoder 输出特征图的位置编码
- `query_pos`: [100, bs, 256] - query embedding 的位置编码

---

## 🟡 中优先级：损失函数优化

### 6. 分类错误计算

**文件**: `models/detr.py:125`

```python
if log:
    # TODO this should probably be a separate loss, not hacked in this one here
    losses['class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
```

**问题**: `class_error` 应该作为单独的损失项，而不是 hack 到现有损失中。

---

### 7. Padding 区域的损失掩码

**文件**: `models/detr.py:175`

```python
# TODO use valid to mask invalid areas due to padding in loss
target_masks, valid = nested_tensor_from_tensor_list(masks).decompose()
```

**问题**: 需要使用 `valid` 掩码来排除 padding 区域对损失计算的影响。

---

### 8. 辅助损失权重

**文件**: `models/detr.py:339`

```python
# TODO this is a hack
if args.aux_loss:
    aux_weight_dict = {}
    for i in range(args.dec_layers - 1):
        aux_weight_dict.update({k + f'_{i}': v for k, v in weight_dict.items()})
    weight_dict.update(aux_weight_dict)
```

**问题**: 辅助损失权重的处理方式是一个临时方案，需要更优雅的实现。

---

## 🟢 低优先级：工具函数改进

### 9. 位置编码参数暴露

**文件**: `models/position_encoding.py:82`

```python
# TODO find a better way of exposing other arguments
position_embedding = PositionEmbeddingSine(N_steps, normalize=True)
```

**问题**: 需要找到更好的方式来暴露位置编码的其他参数。

---

### 10. 通用张量转换

**文件**: `util/misc.py:308`

```python
def nested_tensor_from_tensor_list(tensor_list: List[Tensor]):
    # TODO make this more general
```

**问题**: `nested_tensor_from_tensor_list` 函数需要更通用，支持更多类型的输入。

---

### 11. 不同尺寸图像支持

**文件**: `util/misc.py:315`

```python
# TODO make it support different-sized images
max_size = _max_by_axis([list(img.shape) for img in tensor_list])
```

**问题**: 当前实现假设所有图像尺寸相同，需要支持不同尺寸的图像。

---

## 🟢 低优先级：数据处理

### 12. 分割掩码面积更新

**文件**: `datasets/transforms.py:39`

```python
if "masks" in target:
    # FIXME should we update the area here if there are no boxes?
    target['masks'] = target['masks'][:, i:i + h, j:j + w]
```

**问题**: 当没有边界框时，是否需要更新分割掩码的面积？

---

### 13. 边界框计算注意事项

**文件**: `models/segmentation.py:55`

```python
# FIXME h_boxes takes the last one computed, keep this in mind
bbox_mask = self.bbox_attention(hs[-1], memory, mask=mask)
```

**问题**: `h_boxes` 使用最后计算的结果，需要注意这个依赖关系。

---

## 📚 参考资料

- **DETR 论文**: `DETR：End-to-End Object Detection with Transformers.pdf`
- **关键章节**: Section A.3 (Transformer Architecture Details) 和 Fig.10
- **官方实现**: https://github.com/facebookresearch/detr

---

## ✅ 完成检查清单

- [ ] 实现 Transformer.forward()
- [ ] 实现 TransformerEncoder.forward()
- [ ] 实现 TransformerDecoder.forward()
- [ ] 实现 TransformerEncoderLayer.forward_post()
- [ ] 实现 TransformerEncoderLayer.forward_pre()
- [ ] 实现 TransformerDecoderLayer.forward_post()
- [ ] 实现 TransformerDecoderLayer.forward_pre()
- [ ] 优化损失函数计算
- [ ] 改进工具函数通用性
- [ ] 处理数据增强中的边界情况

---

*最后更新: 2026-07-05*
