var districts = ee.FeatureCollection(
  'projects/ap-crop-analysis/assets/AP_Districts_13_Historical'
);

print('District count — expected 13:', districts.size());
print('District names:', districts.aggregate_array('district').sort());
print('District name and code fields:', districts.select(['district', 'dist_code']));

Map.centerObject(districts, 6);
Map.addLayer(
  districts.style({color: 'blue', fillColor: '00000000', width: 2}),
  {},
  'Historical AP 13 districts'
);