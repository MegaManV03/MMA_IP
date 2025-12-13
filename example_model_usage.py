from train_model import predict

example_property = {
    'location': 'Marbella, Costa del Sol',
    'property_type': 'Villa',
    'bedrooms': 4,
    'bathrooms': 3,
    'indoor_surface_sqm': 250,
    'outdoor_surface_sqm': 100,
    'feature_list': 'Pool|Sea View|Garage|Air Conditioning'
}

predicted_price = predict(example_property)
print(f"Predicted price: €{predicted_price[0]:,.2f}")
