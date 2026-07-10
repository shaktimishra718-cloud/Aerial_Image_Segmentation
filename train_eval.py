def train_fn(dataloader, model, optimizer):
  
  model.train()

  total_loss = 0
  for images, masks in tqdm(dataloader):
    images = images.to(DEVICE)
    masks = masks.to(DEVICE)

    optimizer.zero_grad()
    logits, loss = model(images, masks)
    loss.backward()
    optimizer.step()

    total_loss += loss.item()

  return total_loss/len(dataloader)

def eval_fn(dataloader, model, ):
  
  model.eval()
  total_loss = 0
  with torch.no_grad():
    for images, masks in tqdm(dataloader):
      images = images.to(DEVICE)
      masks = masks.to(DEVICE)
      logits, loss = model(images, masks)
    
      

      total_loss += loss.item()

    return total_loss/len(dataloader)



