"""提示模板+双向Attention"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BackwardAttention(nn.Module):
    """
        后向注意力（causal）
        往前看，使用上三角矩阵作为注意力掩码
    """

    def __init__(self, input_size, num_heads, dropout=0.1):
        super(BackwardAttention, self).__init__()
        self.multihead_attention = nn.MultiheadAttention(input_size, num_heads, dropout=dropout)

    def forward(self, input_tensor):
        input_tensor = input_tensor.permute(1, 0,
                                            2)  # [batch_size, sequence_length, embed_dim] -> [sequence_length, batch_size, embed_dim]

        seq_len = input_tensor.size(0)
        attention_mask = torch.triu(torch.ones((seq_len, seq_len), device=input_tensor.device), diagonal=1)

        # Apply backward attention
        attention_output, _ = self.multihead_attention(input_tensor, input_tensor, input_tensor,
                                                       attn_mask=attention_mask)
        return attention_output


class ForwardAttention(nn.Module):
    """
        前向注意力（future）
        往后看，使用下三角矩阵作为注意力掩码
    """

    def __init__(self, input_size, num_heads, dropout=0.1):
        super(ForwardAttention, self).__init__()
        self.multihead_attention = nn.MultiheadAttention(input_size, num_heads, dropout=dropout)

    def forward(self, input_tensor):
        input_tensor = input_tensor.permute(1, 0,
                                            2)  # [batch_size, sequence_length, embed_dim] -> [sequence_length, batch_size, embed_dim]
        seq_len = input_tensor.size(0)
        attention_mask = torch.tril(torch.ones((seq_len, seq_len), device=input_tensor.device))

        attention_output, _ = self.multihead_attention(input_tensor, input_tensor, input_tensor,
                                                       attn_mask=attention_mask)

        return attention_output


class BidirectionalAttention(nn.Module):
    def __init__(self, input_size):
        super(BidirectionalAttention, self).__init__()
        self.combination = 'Concatenation'
        self.backward_attention = BackwardAttention(input_size, num_heads=8)
        self.forward_attention = ForwardAttention(input_size, num_heads=8)

    def forward(self, input_tensor):
        backward_output = self.backward_attention(input_tensor)
        forward_output = self.forward_attention(input_tensor)

        if self.combination == 'Concatenation':
            output = torch.cat((backward_output, forward_output), dim=-1)
            output = output.permute(1, 0, 2)
            return output
        elif self.combination == 'Addition':
            output = backward_output + forward_output
            output = output.permute(1, 0, 2)
            return output


class PerceptronAttention(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.attn = nn.Linear(in_dim + out_dim, out_dim, bias=False)
        self.v = nn.Linear(out_dim, 1, bias=False)

    def forward(self, q, k):
        """
        :param q: [batch_size, feature_dim]
        :param k: [batch_size, nei_number, feature_dim]
        :return:
        """
        nei_number = k.size(1)
        q = q.unsqueeze(1).repeat(1, nei_number, 1)
        energy = torch.tanh(self.attn(torch.cat((q, k), dim=2)))
        attention = self.v(energy).squeeze(2)
        return F.softmax(attention, dim=1)


class PositionalWiseFeedForward(nn.Module):
    """
    Fully-connected network
    """

    def __init__(self, model_dim=256, ffn_dim=2048, dropout=0.5):
        super(PositionalWiseFeedForward, self).__init__()
        self.w1 = nn.Linear(model_dim, ffn_dim)
        self.w2 = nn.Linear(ffn_dim, model_dim)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(model_dim)

    def forward(self, x):
        residual = x

        x = self.w2(F.relu(self.w1(x)))
        x = self.dropout(x)
        x += residual

        x = self.layer_norm(x)
        output = x
        return output


class multimodal_fusion_layer(nn.Module):
    """
    A layer of fusing features
    """

    def __init__(self, model_dim=256, num_heads=8, ffn_dim=2048, dropout=0.5):
        super(multimodal_fusion_layer, self).__init__()
        self.bi_model = BidirectionalAttention(input_size=model_dim)

        self.feed_forward_1 = PositionalWiseFeedForward(model_dim, ffn_dim, dropout)
        self.feed_forward_2 = PositionalWiseFeedForward(model_dim, ffn_dim, dropout)

        self.fusion_linear = nn.Linear(model_dim * 4, model_dim)

    def forward(self, image_output, text_output, attn_mask=None):
        image_output = image_output.unsqueeze(1)
        text_output = text_output.unsqueeze(1)

        input = torch.cat((image_output, text_output), dim=1)

        bi_output = self.bi_model(input)
        bi_output = bi_output.squeeze(1)

        bi_output = bi_output.reshape(bi_output.size(0), -1)
        output = self.fusion_linear(bi_output)  # [batch_size, 128]

        return output


class NetShareFusion(nn.Module):
    def __init__(self,
                 model_dim,
                 num_layers=1,
                 num_heads=8,
                 ffn_dim=256,
                 dropout=0.5):
        super(NetShareFusion, self).__init__()
        # multimodal fusion
        self.fusion_layers = nn.ModuleList([
            multimodal_fusion_layer(model_dim, num_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, output, text_output, attn_mask):
        for fusion_layer in self.fusion_layers:
            output = fusion_layer(output, text_output, attn_mask)

        return output


if __name__ == '__main__':
    model = NetShareFusion(256)

    attn_mask = None
    image_emb = torch.randn(size=(256,))
    text_emb = torch.randn(size=(256,))

    out = model(image_emb, text_emb, attn_mask)
    print(out.shape)
