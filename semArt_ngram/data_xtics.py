            import re                                                                                       
            from collections import Counter                                                                 
                                                                                                            
            # Read training data                                                                            
            with open('semart_form_train_split.txt', 'r', encoding='utf-8') as f:                           
                lines = [line.strip() for line in f if line.strip()]                                        
                                                                                                            
            # Simple preprocessing and tokenization                                                         
            def preprocess(text):                                                                           
                text = text.lower()                                                                         
                text = re.sub(r'\d+', '<NUM>', text)                                                        
                return text.split()                                                                         
                                        
            all_tokens = []                                                                                 
            sentence_lengths = []                                                                           
            for line in lines:                                                                              
                tokens = preprocess(line)                                                                   
                all_tokens.extend(tokens)                                                                   
                sentence_lengths.append(len(tokens))                                                        
                                                                                                            
            vocab = Counter(all_tokens)                                                                     
                                                                                                            
            print("=== Data Statistics ===")                                                                
            print(f"Total sentences: {len(lines)}")                                                         
            print(f"Total tokens: {len(all_tokens)}")                                                       
            print(f"Vocabulary size: {len(vocab)}")                                                         
            print(f"Avg sentence length: {sum(sentence_lengths)/len(sentence_lengths):.1f} tokens")         
            print(f"Min/Max sentence length: {min(sentence_lengths)}/{max(sentence_lengths)}")              
            print(f"\n=== Vocabulary Distribution ===")                                                     
            print(f"Words appearing 1 time: {sum(1 for w,c in vocab.items() if c == 1)}") 
            print(f"Words appearing 2 times: {sum(1 for w,c in vocab.items() if c == 2)}")                  
            print(f"Words appearing 3+ times: {sum(1 for w,c in vocab.items() if c >= 3)}")                 
            print(f"Words appearing 5+ times: {sum(1 for w,c in vocab.items() if c >= 5)}")                 
                                                                                                            
            # Estimate n-gram coverage                                                                      
            from itertools import product                                                                   
            print(f"\n=== N-gram Sparsity Estimates ===")                                                   
            print(f"Possible bigrams (V²): {len(vocab)**2:,}")                                              
            print(f"Possible trigrams (V³): {len(vocab)**3:,}")                                             
            print(f"Actual bigram count: ~{len(all_tokens)-1:,}")                                           
            print(f"Actual trigram count: ~{len(all_tokens)-2:,}")  