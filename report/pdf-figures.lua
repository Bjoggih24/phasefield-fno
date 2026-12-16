-- Use the matching PDF export for print. HTML keeps the PNG in the source.
function Image(image)
  image.src = image.src:gsub("^(%.%./results/figures/report/[^/]+)%.png$", "%1.pdf")
  return image
end
