//Used satelite
var LandSat9 = 'LANDSAT/LC09/C02/T1_L2';
var MOD11A1061 = "MODIS/061/MOD11A1"; //Daily Land Surface Temperature and Emissivity
var WRI_AQ_flood_hazard = "WRI/Aqueduct_Flood_Hazard_Maps/V2"; //WRI Aqueduct Floods Hazard
var GHSL = 'JRC/GHSL/P2023A/GHS_POP/2025'; //GHSL Population Count

//Time range
var dfmin = '2023-01-01';
var dfmax = '2025-01-01';

//Image collection
var ls9_mask = function(image) {
  var cloudShadowBitMask = (1 << 4);
  var cloudsBitMask = (1 << 3);
  var qa = image.select('QA_PIXEL');
  var mask = qa.bitwiseAnd(cloudShadowBitMask).eq(0)
    .and(qa.bitwiseAnd(cloudsBitMask).eq(0));
  return image.updateMask(mask);
};
var ls9 = function(){
  return ee.ImageCollection(LandSat9)
    .filterBounds(geometry)
    .filterDate(dfmin, dfmax)
    .map(ls9_mask)
    .median()
    .select(['SR_B7','SR_B6','SR_B5','SR_B4','SR_B3','SR_B2','SR_B1'])
    .multiply(0.0000275).add(-0.2)
    .clip(geometry);
};
var mod = function(){
  return ee.ImageCollection(MOD11A1061) 
    .filterDate(dfmin, dfmax)
    .select('LST_Day_1km')
    .map(function(img) {
      return img.multiply(0.02)
        .copyProperties(img, img.propertyNames());
  });
};
var wri = function(){
  return ee.ImageCollection(WRI_AQ_flood_hazard)
    .filter(ee.Filter.and(
      ee.Filter.eq('floodtype', 'inunriver'),
      ee.Filter.eq('returnperiod', 100),
      ee.Filter.eq('climatescenario', 'historical')
      )).first()
    .select('inundation_depth')
    .clip(geometry);
};
var ghsl = function() {
  var img = ee.Image(GHSL)
    .select('population_count');
  img = img.updateMask(img.gt(0)); 
  img = img.clip(geometry);        
  return img;
};

//Additional bands
var Red = ls9().select('SR_B4');
var NIR = ls9().select('SR_B5');
var SWIR1 = ls9().select('SR_B6');
var NDVI = (NIR.subtract(Red)).divide(NIR.add(Red)).rename('NDVI');
var NDWI = (NIR.subtract(SWIR1)).divide(NIR.add(SWIR1)).rename('NDWI');
var NDBI = (SWIR1.subtract(NIR)).divide(SWIR1.add(NIR)).rename('NDBI');
var ls9_w_indices = function(){
  return ls9()
  .addBands(NDVI.rename('NDVI'))
  .addBands(NDWI.rename('NDWI'))
  .addBands(NDBI.rename('NDBI'));
};

//Visual parameter
var default_vp = {
  min:0,
  max:0.3
};
var NDVI_vp = {
  min: 0.00,
  max: 0.80,
  palette: [
		'000000','a50026','d73027','f46d43','fdae61', 'fee08b',
		'ffffbf','d9ef8b','a6d96a','66bd63','1a9850', '006837'
	]
};
var NDWI_vp = {
  min: -0.30,
  max: 0.50,
  palette: [
		'e9ecf6','d4d8ed','bec5e4','a9b2db','939fd2',
		'7d8bc9','6878c0','5265b7','3d51ae', '273ea5'
	]
};
var NDBI_vp = {
  min: -0.40,
  max: 0.30,
  palette: [
		'006837','1a9850','66bd63','a6d96a','d9ef8b', 'ffffbf',
		'fee08b','fdae61','f46d43','d73027','a50026', '000000'
	]
};
var supervised_vp = {
  min: 0, 
  max: 4, 
  palette: [
    'blue','green','yellow','orange','magenta'
  ]
};
var temp_vp = {
  min: 290, 
  max: 310, 
  palette: ['blue', 'cyan', 'yellow', 'orange', 'red']};
var temp_reclass_vp = {	
	min: 1, 
	max: 5, 
	palette: ['blue', 'cyan', 'yellow', 'orange', 'red']
};
var wri_vp = {
  min:0, 
  max:5, 
  palette:['white','blue']
};
var wri_reclass_vp = {
  min: 0, 
  max: 3, 
  palette: ['white','lightblue','blue','navy']
};
var pop_vp = {
  min: 0.0,
  max: 100.0,
  palette:
      ['000004', '320A5A', '781B6C', 'BB3654', 'EC6824', 'FBB41A', 'FCFFA4']
};

//Unsupervised machine learning algorithm
var unsupervised_signature = ls9_w_indices().sample({
  region: geometry,
  scale: 30,
  numPixels: 5000
});
var clusterer = ee.Clusterer.wekaKMeans(5).train(unsupervised_signature);
var unsupervised = ls9_w_indices().cluster(clusterer);

//supervised machine learning algorithm
var aoi_samples = function(){
  return BadanAir
  .merge(Pohon)
  .merge(PertanianLahanKering)
  .merge(LahanTerbangun)
  .merge(TanahTerbuka);
};
var bands = ['SR_B7','SR_B6','SR_B5','SR_B4','SR_B3','SR_B2','SR_B1', 'NDVI', 'NDWI', 'NDBI'];
var supervised_signature = ls9_w_indices().select(bands).sampleRegions({
  collection: aoi_samples(),
  properties: ['LandCover'],
  scale: 30  
}); 
var randomforest = ee.Classifier.smileRandomForest(100).train({
  features: supervised_signature,
  classProperty: 'LandCover',
  inputProperties: bands
}); 
var classification_rf = ls9_w_indices().select(bands).classify(randomforest);

//Area calculation
var luas = ee.Image.pixelArea().addBands(classification_rf).reduceRegion({
    reducer: ee.Reducer.sum().group({
      groupField: 1,
      groupName: 'DN',
    }),
    geometry: geometry,
    scale: 30,
    maxPixels: 10e10
  }).get('groups');

//Temp (or theme template for other)
var temphitungBulanan = function(bulan) {
  bulan = ee.Number(bulan);
  var gambarBulanan = mod()
    .filter(ee.Filter.calendarRange(bulan, bulan, 'month'))
    .mean();
  return gambarBulanan.set('bulan', bulan);
};
var temphitungTahunan = function(tahun) {
  tahun = ee.Number(tahun);
  var gambarTahunan = mod()
    .filterDate(ee.Date.fromYMD(tahun, 1, 1), ee.Date.fromYMD(tahun.add(1), 1, 1))
    .mean();
  return gambarTahunan.set('tahun', tahun);
};
var tempbulan = ee.List.sequence(1, 12);
var tempkoleksiBulanan = ee.ImageCollection(tempbulan.map(temphitungBulanan));
var temptahun = ee.List.sequence(2023, 2025);
var tempkoleksiTahunan = ee.ImageCollection(temptahun.map(temphitungTahunan));
var temp2024 = tempkoleksiTahunan.filter(ee.Filter.eq('tahun', 2024)).first();
var temp2024Clip = temp2024.clip(geometry);
var temp2024Clip_reclass = function(){
  return ee.Image(temp2024Clip)
  .where(temp2024Clip.gt(290).and(temp2024Clip.lte(295)), 1)
  .where(temp2024Clip.gt(295).and(temp2024Clip.lte(300)), 2)
  .where(temp2024Clip.gt(300).and(temp2024Clip.lte(305)), 3)
  .where(temp2024Clip.gt(305).and(temp2024Clip.lte(310)), 4)
  .where(temp2024Clip.gt(310).and(temp2024Clip.lte(315)), 5);
};

//Flood predict
var reclassFlood = function(){
  return wri()
    .where(wri().lte(0.1), 0)
    .where(wri().gt(0.1).and(wri().lte(0.5)), 1)
    .where(wri().gt(0.5).and(wri().lte(1)), 2)
    .where(wri().gt(1), 3);
};

//Minmax
var minmax = ls9_w_indices().reduceRegion({
  reducer: ee.Reducer.minMax(),
  geometry:geometry,
  scale: 30,
  maxPixels: 1e9
});
var temp_minmax = temp2024.reduceRegion({
  reducer: ee.Reducer.minMax(),
  scale: 1000,
  geometry: geometry,
  maxPixels: 1e20
});
var flood_minmax = wri().reduceRegion({
  reducer: ee.Reducer.mean(),
  geometry: geometry,
  scale: 1000,
  maxPixels: 1e13
});
var pop_minmax = ghsl().reduceRegion({
  reducer: ee.Reducer.mean(),
  geometry: geometry,
  scale: 100,
  maxPixels: 1e13
});

//Chart
var chart = ui.Chart.image.series({
  imageCollection: mod(),      
  region: geometry,                
  reducer: ee.Reducer.mean(),    
  scale: 5566,                   
  xProperty: 'system:time_start' 
});
chart.setOptions({
  title: 'Perubahan Suhu di kota Bekasi\n(Tahun 2023-2025)',
  hAxis: {title: 'Time'},          
  vAxis: {title: 'Temperature (K)'},  
  lineWidth: 1,                     
  pointSize: 3                      
});

//Visual 
var mapPanel = ui.Map();
var tempLayer = ui.Map.Layer(temp2024Clip, temp_vp, 'Surface Temp Year 2022');
var tempReclassLayer = ui.Map.Layer(temp2024Clip_reclass(), temp_reclass_vp, 'Reclass Surface Temp Year 2022');
var unsuper_layer = ui.Map.Layer(unsupervised.randomVisualizer(), {}, 'Landcover (KMeans)');
var super_layer = ui.Map.Layer(classification_rf, supervised_vp, 'Landcover (Random forest)');
var wri_layer = ui.Map.Layer(wri(),wri_vp,'Aqueduct Floods data');
var wriReclass_layer = ui.Map.Layer(reclassFlood(),wri_reclass_vp,'Reclass Aqueduct Floods data');
var pop_layer = ui.Map.Layer(ghsl(),pop_vp,'Population Distribution');
mapPanel.centerObject(geometry,10);
mapPanel.addLayer(ls9(), natural_vp, 'AOI');

//Legends Temp
var tempPanel = ui.Panel({
  style: {
    position: 'top-left',
    border: '1px solid gray',
    width: '300px',
    padding: '8px',
    borderRadius: '12px'
  }
});
var intro = ui.Panel([
  ui.Label({
    value: 'Bekasi City Yearly Surface Temperature Analysis',
    style: {fontSize: '20px', fontWeight: 'bold'}
  }),
  ui.Label({
    value: 'This map displays the distribution of annual average surface temperatures within the city of Bekasi based on data from the MOD11A1.061 Terra collection. Surface temperature data were calculated for the period 2024–2025 using the annual count method and averaged to provide a general overview of long-term surface temperature patterns.',
    style: {fontSize: '13px', textAlign: 'justify'}
  })
]);
function makeColorBarParams(palette) {
  return {
    bbox: [0, 0, 1, 0.1],
    dimensions: '100x10',
    format: 'png',
    min: 0,
    max: 1,
    palette: palette
  };
}
var legend = ui.Thumbnail({
  image: ee.Image.pixelLonLat().select(0),
  params: makeColorBarParams(temp_reclass_vp.palette),
  style: {stretch: 'horizontal', margin: '0px 8px', maxHeight: '24px'}
});
var legendLabels = ui.Panel({
  widgets: [
    ui.Label(temp_vp.min, {margin: '4px 8px'}),
    ui.Label(((temp_vp.max + temp_vp.min)/ 2), {margin: '4px 8px', textAlign: 'center', stretch: 'horizontal'}),
    ui.Label(temp_vp.max, {margin: '4px 8px'})
  ],
  layout: ui.Panel.Layout.flow('horizontal')
});
var legendTitle = ui.Label({
  value: 'Surface Temperature Legends (Kelvin)',
  style: {fontWeight: 'bold'}
});
var legendPanel = ui.Panel([legendTitle, legend, legendLabels]);
var sumberLabel = ui.Label({
  value: '🔗 Source : MOD11A1.061 Terra',
  style: {fontWeight: 'bold'},
  targetUrl: 'https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD11A1'
});
tempPanel.add(intro);
tempPanel.add(legendPanel);
tempPanel.add(sumberLabel);

//Legends Unsupervised
var USPanel = ui.Panel({
  style: {
    position: 'top-left',
    border: '1px solid gray',
    width: '300px',
    padding: '8px',
    borderRadius: '12px'
  }
});
var USintro = ui.Panel([
  ui.Label({
    value: 'Bekasi City Unsupervised Land Cover Algorithm',
    style: {fontSize: '20px', fontWeight: 'bold'}
  }),
  ui.Label({
    value: "This map displays the distribution of land cover within the area of Bekasi city with Unsupervised algorithm (KMeans), divided into five mayor categories. Categories is unknown due to it's unsupervised algorithm",
    style: {fontSize: '13px', textAlign: 'justify'}
  })
]);
var USsource1 = ui.Label({
  value: '🔗 Source : What is KMeans Clustering?',
  style: {fontWeight: 'bold'},
  targetUrl: 'https://www.youtube.com/watch?v=JqONmLsRs8Y'
});
var USsource2 = ui.Label({
  value: '🔗 Source : Introduction to K-means Clustering?',
  style: {fontWeight: 'bold'},
  targetUrl: 'https://blogs.oracle.com/ai-and-datascience/introduction-to-k-means-clustering#:~:text=K%2Dmeans%20clustering%20is%20a%20type%20of%20unsupervised,of%20groups%20represented%20by%20the%20variable%20K.'
});
USPanel.add(USintro);
USPanel.add(USsource1);
USPanel.add(USsource2);

//Legends Supervised
var SPanel = ui.Panel({
  style: {
    position: 'top-left',
    border: '1px solid gray',
    width: '300px',
    padding: '8px',
    borderRadius: '12px'
  }
});
var Sintro = ui.Panel([
  ui.Label({
    value: 'Bekasi City Supervised Land Cover Algorithm',
    style: {fontSize: '20px', fontWeight: 'bold'}
  }),
  ui.Label({
    value: "This map displays the distribution of land cover within the area of Bekasi city with Supervised algorithm (Random Forest), divided into five mayor categories. Categories isn't unknown unlike unsupervised algorithm, because the data used for Supervised machine learning is manually inputed by the developer",
    style: {fontSize: '13px', textAlign: 'justify'}
  }),
  ui.Label({
  value: 'Supervised Land Cover Legends',
  style: {fontWeight: 'bold'}
})
]);
var SLegend = [
  {color: 'blue', label: 'Badan air'},
  {color: 'green', label: 'Pohon'},
  {color: 'orange', label: 'Pertanian Lahan Kering'},
  {color: 'yellow', label: 'Lahan Terbangun'},
  {color: 'magenta', label: 'Tanah Terbuka'}
];
var SlegendPanel = ui.Panel({
  layout: ui.Panel.Layout.flow('vertical'),
  style: {
    padding: '8px',
    borderRadius: '10px',
    backgroundColor: 'white',
    stretch: 'horizontal'
  }
});
SLegend.forEach(function(item) {
  var ScolorBox = ui.Label({
    style: {
      backgroundColor: item.color,
      padding: '8px',
      margin: '0 8px 4px 0',
      border: '1px solid black',
      width: '20px',
      height: '20px'
    }
  });
  
  var Slabel = ui.Label({
    value: item.label,
    style: {fontSize: '12px'}
  });
  
  var SlegendRow = ui.Panel({
    widgets: [ScolorBox, Slabel],
    layout: ui.Panel.Layout.flow('horizontal')
  });
  
  SlegendPanel.add(SlegendRow);
});
var Ssource1 = ui.Label({
  value: '🔗 Source : Random Forest, Explained',
  style: {fontWeight: 'bold'},
  targetUrl: 'https://medium.com/data-science/random-forest-explained-a-visual-guide-with-code-examples-9f736a6e1b3c'
});
var Ssource2 = ui.Label({
  value: '🔗 Source : What Is A Random Forest?',
  style: {fontWeight: 'bold'},
  targetUrl: 'https://www.nvidia.com/en-eu/glossary/random-forest/'
});
SPanel.add(Sintro);
SPanel.add(SlegendPanel);
SPanel.add(Ssource1);
SPanel.add(Ssource2);

//Legends Flood Predict
var FPPanel = ui.Panel({
  style: {
    position: 'top-left',
    border: '1px solid gray',
    width: '300px',
    padding: '8px',
    borderRadius: '12px'
  }
});
var FPintro = ui.Panel([
  ui.Label({
    value: 'Bekasi City Flood Prediction',
    style: {fontSize: '20px', fontWeight: 'bold'}
  }),
  ui.Label({
    value: "This map displays the average Flood prediction, it's way, and it's depth for the next 100 years",
    style: {fontSize: '13px', textAlign: 'justify'}
  }),
  ui.Label({
  value: 'Flood Prediction Legends',
  style: {fontWeight: 'bold'}
})
]);
var FPLegend = [
  {color: 'white', label: 'No flood'},
  {color: 'lightblue', label: 'Shallow flood'},
  {color: 'blue', label: 'Moderate flood'},
  {color: 'navy', label: 'Deep flood'}
];
var FPlegendPanel = ui.Panel({
  layout: ui.Panel.Layout.flow('vertical'),
  style: {
    padding: '8px',
    borderRadius: '10px',
    backgroundColor: 'white',
    stretch: 'horizontal'
  }
});
FPLegend.forEach(function(item) {
  var FPcolorBox = ui.Label({
    style: {
      backgroundColor: item.color,
      padding: '8px',
      margin: '0 8px 4px 0',
      border: '1px solid black',
      width: '20px',
      height: '20px'
    }
  });
  
  var FPlabel = ui.Label({
    value: item.label,
    style: {fontSize: '12px'}
  });
  
  var FPlegendRow = ui.Panel({
    widgets: [FPcolorBox, FPlabel],
    layout: ui.Panel.Layout.flow('horizontal')
  });
  
  FPlegendPanel.add(FPlegendRow);
});
var FPsource = ui.Label({
  value: '🔗 WRI Aqueduct Floods Hazard',
  style: {fontWeight: 'bold'},
  targetUrl: 'https://developers.google.com/earth-engine/datasets/catalog/WRI_Aqueduct_Flood_Hazard_Maps_V2#description'
});
FPPanel.add(FPintro);
FPPanel.add(FPlegendPanel);
FPPanel.add(FPsource);

//Legends Pop
var POPPanel = ui.Panel({
  style: {
    position: 'top-left',
    border: '1px solid gray',
    width: '300px',
    padding: '8px',
    borderRadius: '12px'
  }
});
var POPintro = ui.Panel([
  ui.Label({
    value: 'Bekasi City Average Population by the Area of 100m x 100m',
    style: {fontSize: '20px', fontWeight: 'bold'}
  }),
  ui.Label({
    value: 'This map displays the distribution of population /pixel grid, worth of 100m x 100m /pixel grid.',
    style: {fontSize: '13px', textAlign: 'justify'}
  })
]);
function POPmakeColorBarParams(palette) {
  return {
    bbox: [0, 0, 1, 0.1],
    dimensions: '100x10',
    format: 'png',
    min: 0,
    max: 1,
    palette: palette
  };
}
var POPlegend = ui.Thumbnail({
  image: ee.Image.pixelLonLat().select(0),
  params: makeColorBarParams(pop_vp.palette),
  style: {stretch: 'horizontal', margin: '0px 8px', maxHeight: '24px'}
});
var POPlegendLabels = ui.Panel({
  widgets: [
    ui.Panel([
      ui.Label({
        value: 'Less crowded',
        style: {
          fontSize: '13px',
          margin: '4px 8px',
          textAlign: 'left',
          stretch: 'horizontal'
        }
      })
    ], ui.Panel.Layout.flow('horizontal'), {stretch: 'horizontal'}),
    ui.Panel([
      ui.Label({
        value: 'More crowded',
        style: {
          fontSize: '13px',
          margin: '4px 8px',
          textAlign: 'right',
          stretch: 'horizontal'
        }
      })
    ], ui.Panel.Layout.flow('horizontal'), {stretch: 'horizontal'})
  ],
  layout: ui.Panel.Layout.flow('horizontal'),
  style: {stretch: 'horizontal'}
});
var POPlegendTitle = ui.Label({
  value: 'Population Legends',
  style: {fontWeight: 'bold'}
});
var POPlegendPanel = ui.Panel([POPlegendTitle, POPlegend, POPlegendLabels]);
var POPsumberLabel = ui.Label({
  value: '🔗 Source : GHSL: Global population surfaces',
  style: {fontWeight: 'bold'},
  targetUrl: 'https://developers.google.com/earth-engine/datasets/catalog/JRC_GHSL_P2023A_GHS_POP#description'
});
POPPanel.add(POPintro);
POPPanel.add(POPlegendPanel);
POPPanel.add(POPsumberLabel);

//Legends Desc
var descPanel = ui.Panel({
  style: {
    position: 'top-right', 
    border: '1px solid gray',
    width: '320px',            
    height: '100%',            
    padding: '8px',
    borderRadius: '12px'
  },
  layout: ui.Panel.Layout.flow('vertical')
});
var desc = ui.Panel([
  ui.Label({
    value: 'Bekasi City',
    style: {fontSize: '20px', fontWeight: 'bold'}
  }),
  ui.Label({
  value: 'Bekasi isn’t just a city — it’s a feeling. A mix of heat, traffic, and the warmth of home. In the daytime, the sun’s like it’s overachieving, burning so bright it makes you question your entire existence. But when night falls, the streetlights start to glow, and the sound of passing motorbikes turns into the rhythm of a city that never really sleeps. 🌃\n',
  style: {fontSize: '13px', textAlign: 'justify'}
  }),
  ui.Label({
  value: 'There’s something strange yet beautiful about Bekasi. The heat hurts, but the vibe pulls you back. Like that annoying person you still can’t stop thinking about. The youth hang out while complaining, “Bekasi gini amat ya?” — yet the next day, they’re right back in the same spot. Because that’s just how Bekasi is — exhausting, but impossible to let go of. 💫\n',
  style: {fontSize: '13px', textAlign: 'justify'}  
  }),
  ui.Label({
  value: 'And even though people love to joke about “Planet Bekasi,” for those born and raised here, this isn’t another planet — it’s a small world where dreams quietly take shape. A place where the sun might scorch your skin, but also fires up your spirit. Because in Bekasi, even the sun never gets lazy to shine. ☀️❤️\n',
  style: {fontSize: '13px', textAlign: 'justify'}  
  }),
  ui.Label({
    value: ' ',
    style: {fontSize: '15px', fontWeight: 'bold'}
  }),
  ui.Label({
    value: 'Legend Toggle',
    style: {fontSize: '15px', fontWeight: 'bold'}
  })
  
]);
descPanel.add(desc);

//Legends Toggle
var cbTemp = ui.Checkbox({
  label: 'Show Temperature Legend Panel',
  value: false,
  style: {fontSize: '13px'}
});
var cbUnsuper = ui.Checkbox({
  label: 'Show Unsupervised Land Cover Algorithm Panel',
  value: false,
  style: {fontSize: '13px'}
});
var cbSuper = ui.Checkbox({
  label: 'Show Supervised Land Cover Algorithm Panel',
  value: false,
  style: {fontSize: '13px'}
});
var cbFlood = ui.Checkbox({
  label: 'Show Flood Prediction Panel',
  value: false,
  style: {fontSize: '13px'}
});
var cbPop = ui.Checkbox({
  label: 'Show Population Distribution Panel',
  value: false,
  style: {fontSize: '13px'}
});

//Toggle Function
var allCheckboxes = [cbTemp, cbUnsuper, cbSuper, cbFlood, cbPop];
function setActiveCheckbox(activeCb) {
  allCheckboxes.forEach(function(cb) {
    cb.setValue(cb === activeCb);
  });
  mapPanel.layers().reset();
  mapPanel.addLayer(ls9(), natural_vp, 'AOI');
  mapPanel.centerObject(geometry,10);
  if (activeCb === cbTemp) {
    mapPanel.remove(SPanel);
    mapPanel.remove(USPanel); 
    mapPanel.remove(FPPanel);
    mapPanel.remove(POPPanel);
    mapPanel.centerObject(geometry,10);
    mapPanel.add(tempLayer);
    mapPanel.add(tempReclassLayer);
    mapPanel.add(tempPanel); 
  } 
  else if (activeCb === cbUnsuper) {
    mapPanel.remove(SPanel); 
    mapPanel.remove(tempPanel);
    mapPanel.remove(FPPanel);
    mapPanel.remove(POPPanel);
    mapPanel.centerObject(geometry,10);
    mapPanel.add(unsuper_layer);
    mapPanel.add(USPanel); 
  } 
  else if (activeCb === cbSuper) {
    mapPanel.remove(USPanel); 
    mapPanel.remove(tempPanel); 
    mapPanel.remove(FPPanel);
    mapPanel.remove(POPPanel);
    mapPanel.centerObject(geometry,10);
    mapPanel.add(super_layer);
    mapPanel.add(SPanel); 
  }
  if (activeCb === cbFlood) {
    mapPanel.remove(SPanel);
    mapPanel.remove(USPanel); 
    mapPanel.remove(tempPanel); 
    mapPanel.remove(POPPanel);
    mapPanel.centerObject(geometry,10);
    mapPanel.add(wri_layer);
    mapPanel.add(wriReclass_layer);
    mapPanel.add(FPPanel); 
  }
  if (activeCb === cbPop) {
    mapPanel.remove(SPanel);
    mapPanel.remove(USPanel); 
    mapPanel.remove(tempPanel); 
    mapPanel.remove(FPPanel);
    mapPanel.centerObject(geometry,10);
    mapPanel.add(pop_layer);
    mapPanel.add(POPPanel); 
  }
}
cbTemp.onChange(function(checked) {
  if (checked) setActiveCheckbox(cbTemp);
});
cbUnsuper.onChange(function(checked) {
  if (checked) setActiveCheckbox(cbUnsuper);
});
cbSuper.onChange(function(checked) {
  if (checked) setActiveCheckbox(cbSuper);
});
cbFlood.onChange(function(checked) {
  if (checked) setActiveCheckbox(cbFlood);
});
cbPop.onChange(function(checked) {
  if (checked) setActiveCheckbox(cbPop);
});
descPanel.add(cbTemp);
descPanel.add(cbUnsuper);
descPanel.add(cbSuper);
descPanel.add(cbFlood);
descPanel.add(cbPop);

//Legends Window Insert
ui.root.clear();
mapPanel.add(descPanel);
ui.root.add(mapPanel);

//Data Calculation & Statistics Output
print('Minimum & Maximum Bands Reflection',minmax);
print('List of bands used',ls9_w_indices());
print('Area calculation',luas);
print('Monthly Temp Data Collection (K)',tempkoleksiBulanan);
print('Yearly Temp Data Collection (K)',tempkoleksiTahunan);
print('Minimum & Maximum Surface Temperature (K)',temp_minmax);
print('Data Chart',chart); 
print('Bekasi Average Flood Depth (m)',flood_minmax);
print('Average Population by Area of 100m x 100m', pop_minmax);
