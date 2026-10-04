# Cart and checkout requirements

## REQ-CART-001 Add to cart
Each product on the inventory page has an Add to cart button.
After adding, the button changes to Remove and the cart badge shows the item count.
The inventory lists six products.

## REQ-CART-002 Remove from cart
Removing an item decreases the badge count. The badge disappears at zero items.

## REQ-CHK-001 Shipping information
Checkout step one requires first name, last name and postal code.
A missing field shows an error such as "Error: First Name is required".

## REQ-CHK-002 Order summary
Step two shows the item total, tax and total price. Tax is 8 percent of the item total.

## REQ-CHK-003 Completion
Finishing the order shows "Thank you for your order!" and the cart is emptied.