import torch
from engine.model.loader import ModelLoader



class ModelRunner():
    def __init__(self,model_path,device="cuda",dtype=torch.float16):
        self.model_path=model_path
        self.device=device
        self.dtype=dtype
        self.model=None
        self.tokenizer=None

        self.loader=ModelLoader(self.model_path,self.device,self.dtype)
        self.model=self.loader.load_model()
        self.tokenizer=self.loader.load_tokenizer()
        self.num_attention_heads=self.model.config.num_attention_heads
        self.num_key_value_heads=self.model.config.num_key_value_heads
        self.hidden_size=self.model.config.hidden_size
        self.head_dim=self.model.config.head_dim
        self.num_hidden_layers=self.model.config.num_hidden_layers


    def prepare_input(self,prompt):
        if self.tokenizer is not None:
            data=self.tokenizer(prompt,
                                return_tensors="pt",
                                padding=True)
            prepared_input=data["input_ids"].to(self.device)
            attention_mask=data["attention_mask"].to(self.device)
            return prepared_input,attention_mask
        raise RuntimeError("分词器尚未加载。")

    
    def forward(self,input_ids,attention_mask,past_key_values=None,position_ids=None):
        if self.model is not None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 0)
            if position_ids is None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids.masked_fill_(attention_mask == 0, 0)
            with torch.inference_mode():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=True,
                    past_key_values=past_key_values
                )
            
            return outputs
        raise RuntimeError("模型尚未加载。")
