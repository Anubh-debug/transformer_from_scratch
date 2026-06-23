import torch
import torch.nn as nn
import math
import torch.nn.Functional as F

def get_device():
    return torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_sequence_length):
        super().__init__()
        self.max_sequence_length=max_sequence_length
        self.d_model=d_model

    def forward(self):
        even_i=torch.arange(0, self.d_model, 2).float()
        denominator=torch.power(10000, even_i/self.d_model)
        position=(torch.arange(self.max_sequence_length).reshape(self.max_sequence_length, 1))
        even_PE=torch.sin(position/denominator)
        odd_PE=torch.cos(position/denominator)
        stacked=torch.stack([even_PE, odd_PE], dim=2)
        PE=torch.flatten(stacked, start_dim=1, end_dim=2)
        return PE


class SentenceEmbedding(nn.Module):
    "For a given sentence, return an embedding"
    def __init__(self, max_sequence_length, d_model, language_to_index, START_TOKEN, END_TOKEN, PAD_TOKEN):
        super().__init__()
        self.vocab_size=len(language_to_index)
        self.max_sequence_length=max_sequence_length
        self.embedding=nn.Embedding(self.vocab_size, d_model) #a lookup table for embedding of different indicies
        self.language_to_index=language_to_index
        self.position_encoder=PositionalEncoding(d_model, max_sequence_length)
        self.dropout=nn.Dropout(p=0.1)
        self.START_TOKEN=START_TOKEN
        self.PAD_TOKEN=PAD_TOKEN
        self.END_TOKEN=END_TOKEN

    def batch_tokenize(self, batch, start_token, end_token):

        def tokenize(sentence, start_token, end_token):
            sentence_word_indicies=[self.language_to_index[token] for token in list(sentence)]
            if start_token:
                sentence_word_indicies.insert(0, self.language_to_index[self.START_TOKEN])
            if end_token:
                sentence_word_indicies.append(self.language_to_index[self.END_TOKEN])
            for _ in range(len(sentence_word_indicies), self.max_sequence_length):
                sentence_word_indicies.append(self.language_to_index[self.PAD_TOKEN])
            return torch.tensor(sentence_word_indicies)
        
        tokenized=[]
        for sentence_num in range(len(batch)):
            tokenized.append(tokenize(batch[sentence_num], start_token, end_token))
        tokenized=torch.stack(tokenized)
        return tokenized.to(get_device())
    
    def forward(self, x, start_token, end_token):
        x=self.batch_tokenize(x, start_token, end_token)
        x=self.embedding(x)
        pos=self.position_encoder().to(get_device())
        x = self.dropout(x+pos)
        return x

def scaled_dot_product(q, k, v, mask=None):
    d_k=k.size()[-1]
    scaled=torch.matmul(q, k.transpose(-1, -2))/math.sqrt(d_k)
    if mask is not None:
        scaled=scaled.permute(1, 0, 2, 3)+mask
        scaled=scaled.permute(1, 0, 2, 3)
    attention=F.softmax(scaled, dim=-1)
    values=torch.matmul(attention, v)
    return values, attention



class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model=d_model
        self.num_heads=num_heads
        self.head_dim=d_model//num_heads
        self.qkv_layer=nn.Linear(d_model, 3*d_model)
        self.linear_layer=nn.Linear(d_model, d_model)

    def forward(self, x, mask):
        batch_size, sequence_length, d_model=x.size()
        qkv=self.qkv_layer(x) #30 X 200 X 1536
        qkv=qkv.reshape(batch_size, sequence_length, self.num_heads, 3*self.head_dim)
        qkv=qkv.permute(0, 2, 1, 3)
        q, k, v=qkv.chunk(3, dim=-1)
        values, attention=scaled_dot_product(q, k, v, mask)
        values=values.permute(0, 2, 1, 3).reshape(batch_size, sequence_length, self.num_heads*self.head_dim)
        out=self.linear_layer(values)
        return out

class LayerNormalization(nn.Module):
    def __init__(self, parameters_shape, eps=1e-5):
        super().__init__()
        self.parameters_shape=parameters_shape
        self.eps=eps
        self.gamma=nn.Parameter(torch.ones(parameters_shape))
        self.beta=nn.Parameter(torch.zeros(parameters_shape))
    
    def forward(self, inputs):
        dims=[-(i+1) for i in range(self.parameters_shape)]
        mean=inputs.mean(dim=dims, keepdim=True)
        var=((inputs-mean)**2).mean(dim=dims, keepdim=True)
        std=(var+self.eps).sqrt()
        y=(inputs-mean)/std
        out=self.gamma*y+self.beta
        return out

class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model, ffn_hidden, drop_prob=0.1):
        super(PositionWiseFeedForward,self).__init__()
        self.linear1=nn.Linear(d_model, ffn_hidden)
        self.linear2=nn.Linear(ffn_hidden, d_model)
        self.dropout=nn.Dropout(p=drop_prob)
        self.relu=nn.ReLU()

    def forward(self, inputs):
        inputs=self.linear1(inputs)
        inputs=self.relu(inputs)
        inputs=self.dropout(inputs)
        out=self.linear2(x)
        return out

class EncoderLayer(nn.Module):
    def __init__(self, d_model, ffn_hidden, num_heads, drop_prob):
        super(EncoderLayer, self).__init__()
        self.attention=MultiHeadAttention(d_model, num_heads)
        self.norm1=LayerNormalization(parameters_shape=[d_model])
        self.dropout1=nn.Dropout(p=drop_prob)
        self.ffn=PositionWiseFeedForward(d_model, ffn_hidden, drop_prob)
        self.norm2=LayerNormalization(parameters_shape=[d_model])
        self.dropout2=nn.Dropout(p=drop_prob)

    
    def forward(self, x, self_attention_mask):
        _x=x.clone()#residual
        x=self.attention(x, mask=self_attention_mask)
        x=self.dropout1(x)
        x=self.norm1(x+_x)
        _x=x.clone()#residual
        x=self.ffn(x)
        x=self.dropout2(x)
        x=self.norm2(x+_x)
        return x


class SequentialEncoder(nn.Sequential): #nn.Sequential takes only one input, so we are defining a class
    # so that we give multiple inputs. this will override the forward funtion of nn.Sequential
    def forward(self, *inputs):
        x, self_attention_mask=inputs
        for modules in self._modules.values():
            x = modules(x, self_attention_mask)
        return x


class Encoder(nn.Module):
    def __init__(self, d_model, ffn_hidden, num_heads, drop_prob, num_layers, max_sequence_length, 
                               language_to_index, START_TOKEN, PAD_TOKEN, END_TOKEN):
        super().__init__()
        self.sentence_embedding = SentenceEmbedding(max_sequence_length, d_model, language_to_index, START_TOKEN,
                                                     END_TOKEN, PAD_TOKEN)
        self.layers = SequentialEncoder(*[EncoderLayer(d_model, ffn_hidden, num_heads, drop_prob) for _ 
                                          in range(num_layers)])
        
    def forward(self, x, self_attention_mask, start_token, end_token):
        x = self.sentence_embedding(x, start_token, end_token)
        x = self.layers(x, self_attention_mask)
        return x
        

class MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model=d_model
        self.num_heads=num_heads
        self.head_dim=d_model//num_heads
        self.kv_layer=nn.Linear(d_model, 2*d_model)
        self.q_layer=nn.Linear(d_model, d_model)
        self.linear_layer=nn.Linear(d_model, d_model)

    def forward(self, x, y, mask):
        batch_size, sequence_length, d_model=x.size()
        kv=self.kv_layer(x)
        q=self.q_layer(y)
        kv=kv.reshape(batch_size, sequence_length, self.num_heads, self.head_dim)
        q=q.reshape(batch_size, sequence_length, self.num_heads, self.head_dim)
        kv=kv.permute(0, 2, 1, 3)
        q=q.permute(0, 2, 1, 3)
        k, v=kv.chunk(2, dim=-1)
        values, attention=scaled_dot_product(q, k, v, mask)
        values=values.permute(0, 2, 1, 3).reshape(batch_size, sequence_length, d_model)
        values=self.linear_layer(values)
        return values


class SequentialDecoder(nn.Sequential):
    def forward(self, *inputs):
        x, y, self_attention_mask, cross_attention_mask=inputs
        for modules in self._modules.values():
            y=modules(x, y, self_attention_mask, cross_attention_mask)
        return y
    
class DecoderLayer(nn.Module):
    def __init__(self, d_model, ffn_hidden, num_heads, drop_prob):
        super(DecoderLayer, self).__init__()
        self.self_attention=MultiHeadAttention(d_model, num_heads)
        self.norm1=LayerNormalization(parameters_shape=[d_model])
        self.dropout1=nn.Dropout(p=drop_prob)

        self.encoder_decoder_attention=MultiHeadCrossAttention(d_model, num_heads)
        self.norm2=LayerNormalization(parameters_shape=[d_model])
        self.dropout2=nn.Dropout(p=drop_prob)

        self.ffn=PositionWiseFeedForward(d_model, ffn_hidden, drop_prob)
        self.norm3=LayerNormalization(parameters_shape=[d_model])
        self.dropout3=nn.Dropout(p=drop_prob)

    def forward(self, x, y, self_attention_mask, cross_attention_mask):
        _y=y.clone()
        y=self.self_attention(y, mask=self_attention_mask)
        y=self.dropout1(y)
        y=self.norm1(y+_y)
        

        _y=y.clone()
        y=self.encoder_decoder_attention(x, y, mask=cross_attention_mask)
        y=self.dropout2(y)
        y=self.norm2(y+_y)
        

        _y=y.clone()
        y=self.ffn(y)
        y=self.dropout3(y)
        y=self.norm3(y+_y)
        return y


        
class Decoder(nn.Module):
    def __init__(self, d_model, ffn_hidden, num_heads, drop_prob, num_layers, max_sequence_length,
                 language_to_index, START_TOKEN, PAD_TOKEN, END_TOKEN):
        super().__init__()
        self.sentence_embedding = SentenceEmbedding(max_sequence_length, d_model, language_to_index, START_TOKEN,
                                                     END_TOKEN, PAD_TOKEN)
        self.layers = SequentialDecoder(*[DecoderLayer(d_model, ffn_hidden, num_heads, drop_prob) for _ 
                                          in range(num_layers)])
        
    def forward(self, x, y, self_attention_mask, cross_attention_mask, start_token, end_token):
        y=self.sentence_embedding(y, start_token, end_token)
        y=self.layers(x, y, self_attention_mask, cross_attention_mask)
        return y

class Transformer(nn.Module):
    def __init__(self,
                 d_model,
                 ffn_hidden,
                 num_heads,
                 drop_prob,
                 num_layers,
                 max_sequence_length,
                 hin_vocab_size,
                 english_to_index,
                 hindi_to_index,
                 START_TOKEN,
                 END_TOKEN,
                 PAD_TOKEN):
        super().__init__()
        self.encoder = Encoder(d_model, ffn_hidden, num_heads, drop_prob, num_layers, max_sequence_length, 
                               english_to_index, START_TOKEN, PAD_TOKEN, END_TOKEN)
        self.decoder = Decoder(d_model, ffn_hidden, num_heads, drop_prob, num_layers, max_sequence_length,
                               hindi_to_index, START_TOKEN, PAD_TOKEN, END_TOKEN)
        self.linear = nn.Linear(d_model, hin_vocab_size)
        self.device = get_device()
    
    def forward(self, 
                x,
                y,
                encoder_self_attention_mask=None,
                decoder_self_attention_mask=None,
                decoder_cross_attention_mask=None,
                enc_start_token=False,
                enc_end_token=False,
                dec_start_token=False,
                dec_end_token=False):
        x=self.encoder(x, encoder_self_attention_mask, enc_start_token, enc_end_token)
        out=self.decoder(x, y, decoder_self_attention_mask, decoder_cross_attention_mask, dec_start_token,
                         dec_end_token)
        out=self.linear(out)
        return out