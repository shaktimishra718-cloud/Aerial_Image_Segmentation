idx = 30

model.load_state_dict(torch.load('/content/best_model.pt')) 
image , mask = validset[idx]

logits_mask = model(image.to(DEVICE).unsqueeze(0))
pred_mask = torch.sigmoid(logits_mask)
pred_mask = (pred_mask > 0.5) * 1
