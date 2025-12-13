from pathlib import Path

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

example_image_folder = Path(__file__).resolve().parent / 'images' / 'R4683133'

predicted_price = predict(example_property, image_folder=example_image_folder)
print(f"Predicted price: €{predicted_price[0]:,.2f}")
