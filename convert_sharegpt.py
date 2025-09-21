#!/usr/bin/env python3

import json
import os
import sys

def convert_sharegpt_data(input_file, output_file):
    examples = []
    with open(input_file, "r") as fin:
        examples.extend(json.load(fin))
    
    print(f"Loaded {len(examples)} examples from {input_file}")
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, "w") as fout:
        invalid_cnt = 0
        valid_cnt = 0
        for idx, example in enumerate(examples):
            messages = []
            valid = True
            for message in example["conversations"]:
                if message["from"] == "human" or message["from"] == "user":
                    messages.append({
                        "role": "user",
                        "content": message["value"]
                    })
                elif message["from"] == "gpt" or message["from"] == "chatgpt":
                    messages.append({
                        "role": "assistant",
                        "content": message["value"]
                    })
                elif message["from"] == "system":
                    valid = False
                    invalid_cnt += 1
                    break
                elif message["from"] == "bing":
                    valid = False
                    invalid_cnt += 1
                    break
                else:
                    print(f"Unknown message sender: {message['from']}")
                    valid = False
                    invalid_cnt += 1
                    break
            
            if messages and valid and len(messages) >= 2:
                fout.write(json.dumps({
                    "dataset": "sharegpt",
                    "id": f"sharegpt_{example['id']}",
                    "messages": messages
                }) + "\n")
                valid_cnt += 1
        
        print(f"Converted {valid_cnt} valid examples")
        if invalid_cnt > 0:
            print(f"Skipped {invalid_cnt} invalid examples")

if __name__ == "__main__":
    input_file = "/data1/cjh/Alignment/data/processed/sharegpt_split.json"
    output_file = "/data1/cjh/Alignment/data/processed/sharegpt/sharegpt_data.jsonl"
    
    convert_sharegpt_data(input_file, output_file)
    print("Conversion completed!")