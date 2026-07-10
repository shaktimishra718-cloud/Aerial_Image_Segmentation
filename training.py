optimizer = torch.optim.Adam(model.parameters(), lr=LR)
best_loss = np.inf

for i in range(EPOCHS):
  train_loss = train_fn(trainloader, model, optimizer)
  valid_loss = eval_fn(validloader, model)

  if valid_loss < best_loss:
    
    torch.save(model.state_dict(), 'best_model.pt')
    print("Saved Best Model!")
    best_loss = valid_loss

  print(f"Epoch : {i+1}")
  print(f"Train Loss : {train_loss:.4f}")
  print(f"Valid Loss : {valid_loss:.4f}")
