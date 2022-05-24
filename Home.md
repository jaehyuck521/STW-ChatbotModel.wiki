Welcome to the STW-ChatbotModel wiki!

# Our STW -chatbot model source wiki
Gachon University graduation project

Mind-cure chatbot with hospital, general communication dataset

# Preparation
Install needed package
  - Implementation environment

`
pytorch: 1.10.0, torchtext: 0.11.0, soynlp
`
``` 
pip install torchtext==0.11.0
pip install torch==1.10.0+cu102 torchvision==0.11.0+cu102 torchaudio==0.10.0
pip install soynlp(tokenizer)
```
# Dataset
- We collect the data with AI-Hub, 웰니스_대화_스크립트 데이터셋, It is collected by Yonsei hospital
- Our dataset included this repository dataset, https://github.com/songys/Chatbot_data
- Our dataset number's are 309321 communication data with question and answer in korean.
- The number of communication dataset is rare with enormous numbers.

## Our dataset example
<img width="550" alt="image" src="https://user-images.githubusercontent.com/74089524/168461899-51222b94-e350-48c1-be29-154dcf7d716e.png">

# Model implementation 
- We use the model structure based on Transformer, excellent performance in natural language part.
- We refer paper "Attention is all you neeed"

### Transformer structure
![image](https://user-images.githubusercontent.com/74089524/168462013-07919f5d-bd46-4642-b7fe-0669dbfd6222.png)

# Process
- Training by chatbot_v4_train.py 
- Predict the answer with question in deployment_v3.py
### We can get the answer with this function get_chatbot_instance
```
def get_chatbot_instance(model_name, output_dir, num_epoch):
    ## Load pickle
    with open(os.path.join(output_dir, "transformermodel_" + model_name + "_Q.pickle"),"rb") as fr:
        Q = pickle.load(fr)
        
    with open(os.path.join(output_dir, "transformermodel_" + model_name + "_A.pickle"),"rb") as fr:
        A = pickle.load(fr)
        
    with open(os.path.join(output_dir, "transformermodel_" + model_name + "_HYPE.pickle"),"rb") as fr:
        [VOCAB_SIZE, text_embedding_vectors, NUM_LAYERS, D_FF, D_MODEL, NUM_HEADS, DROPOUT] = pickle.load(fr)
    VOCAL_SIZE_ = VOCAB_SIZE
    PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN = Q.vocab.stoi['<pad>'], Q.vocab.stoi['<SOS>'], Q.vocab.stoi['<EOS>'], Q.vocab.stoi['<unk>']
    cuda_num = "cuda:0"
    device = torch.device(cuda_num if torch.cuda.is_available() else "cpu")
            
    net_trained = transformer(text_embedding_vectors = text_embedding_vectors, vocab_size=VOCAB_SIZE, num_layers=NUM_LAYERS, d_ff=D_FF, d_model=D_MODEL, num_heads=NUM_HEADS, dropout=DROPOUT).to(device)
    net_trained.load_state_dict(torch.load(os.path.join(output_dir, "transformermodel_" + model_name + "_model_"+str(num_epoch)+".pt")))
    def stoi(vocab, token, max_len):
      #
      indices=[]
      token.extend(['<pad>'] * (max_len - len(token)))
      for string in token:
        if string in vocab:
          i = vocab.index(string)
        else:
          i = 0
        indices.append(i)
      return torch.LongTensor(indices).unsqueeze(0)
    
    def itos(vocab, indices):
      text = []
      for i in indices.cpu()[0]:
        if i==1:
          break
        else:
          if i not in [PAD_TOKEN, START_TOKEN, END_TOKEN]:
              if i != UNK_TOKEN:
                  text.append(vocab[i])
              else:
                  text.append('??')
      return " ".join(text)
    
    
    def evaluate(net_trained, input_sentence):
        VOCAB_SIZE = VOCAL_SIZE_
        device = torch.device(cuda_num if torch.cuda.is_available() else "cpu")
        tokenizer = LTokenizer()
        token = tokenizer(input_sentence)
        input = stoi(Q.vocab.itos, token, VOCAB_SIZE).to(device)
        output = torch.LongTensor(1, 1).fill_(START_TOKEN).to(device)
        for i in range(VOCAB_SIZE):
            predictions = net_trained(input, output)
            predictions = predictions[:, -1:, :]
                                
            #                                      PAD, UNK, START 토큰 제외
            predicted_id = torch.argmax(predictions[:,:,3:], axis=-1) + 3
            if predicted_id == END_TOKEN:
                predicted_id = predicted_id
                break
            output = torch.cat((output, predicted_id),-1)
        return output
    

    
    def predict(sentence):
      out = evaluate(net_trained, sentence)
      out_text = itos(Q.vocab.itos, out)
      print('input = [{0}]'.format(sentence))
      print('output = [{0}]'.format(out_text))
      return out_text
  
    
  
    return predict
```

# Chatbot usage
```
# model loading
model_name = "v3_preprocessed"
output_dir = "./snapshot_v3_preprocessed_DModel256_batch64_vocab400_minfreq25_preprocessed2_data"
num_epoch = 99
predict_instance = get_chatbot_instance(model_name, output_dir, num_epoch)
# predict the sanswer
print(predict_instance("심심해"))
```


- We store using model_name, output_dir, num_epoch
- token_analyzer.py analyze the vocabulary frequency
- The model file is in the snapshot_v3_preprocessed_DModel256_batch64_vocab400_minfreq25_preprocessed2_data folder

# Hyperparameter adjusting
- We adjust the batch size, vocab size, minfreq, epoch
- The best output is batch 64, vocab 400, minfreq25, epoch 100 (More epoch can't implemented GPU issue)

# snapshot_v3_preprocessed description
- Loss change with epoch
<img width="483" alt="image" src="https://user-images.githubusercontent.com/74089524/168462536-1c387976-5eb2-499b-8918-a6f583398db6.png">

- We can adjust hyperparameter in training code
- pickle file(include vocab info, hyperparameter info in training, use when building model)
- Pickle file is good for storage and latency

# Badmemory Classification Model
- The model is stored with name(best_model.h) in Emotion Classification Model folder
- We use the '한국어_단발성_대화_데이터셋.xlsx' for training
- We divide
1. 공포,분노,혐오, 슬픔, 놀람-> 나쁜 기억 
2. 중립, 행복 -> 나쁜 기억 X
<img width="349" alt="image" src="https://user-images.githubusercontent.com/74089524/168464115-6f4ac090-e20a-453e-ad17-0e6c9b1ed492.png">

-Usage

```
loaded_model = load_model('best_model.h5')
score = float(loaded_model.predict(pad_new)) # 예측
    if(score > 0.5):
        print("{:.2f}% 확률로 나쁜 기억이 아닙니다.".format(score * 100))
    else:
        print("{:.2f}% 확률로 나쁜 기억입니다.".format((1 - score) * 100))
```
# Deployment
-We upload the model on AWS EC2 instance
-We compose the server with Flask framework.

## Server API code
<img width="349" alt="image" src="https://user-images.githubusercontent.com/74089524/168464704-0a5fa8db-b651-430c-8679-68be6c7468ff.png">

## Android access the chatbot model with HTTP Request by JSON
```
URL url = new URL("http://ec2-3-36-99-116.ap-northeast-2.compute.amazonaws.com:5000/param");
````
- Server is driven by Nginx

# Our related wiki page
1. APP wiki(https://github.com/parksubin1313/STW/wiki)
2. Server wiki(https://github.com/jaehyuck521/STW-server/wiki)
3. Chatbot Learning repository(https://github.com/jaehyuck521/ChatbotPractice-Pytorch)




