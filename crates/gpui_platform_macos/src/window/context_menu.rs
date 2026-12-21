//! Native context menus: an `NSMenu` popped up over the window's view.

use std::{cell::Cell, ffi::CStr, sync::OnceLock};

use gpui::{Pixels, PlatformContextMenuItem, Point};
use objc2::{
    MainThreadMarker, MainThreadOnly as _, class, msg_send,
    rc::Retained,
    runtime::{AnyClass, AnyObject, ClassBuilder, Sel},
    sel,
};
use objc2_app_kit::{NSControlStateValueOn, NSEventModifierFlags, NSMenu, NSMenuItem, NSView};
use objc2_foundation::{NSInteger, NSPoint, NSString};

use crate::events::key_to_menu_equivalent;

const CHOSEN_IVAR: &CStr = c"chosen";
/// The tag of an item that reports nothing when chosen (a submenu's own item).
const NO_ID: NSInteger = -1;

/// Shows `items` at `position` (window coordinates, from the top left) over `view`, and
/// returns the id of the chosen item. Tracks the menu modally: call it outside any GPUI
/// update.
///
/// # Safety
///
/// `view` must be a live `NSView` in a window.
pub(super) unsafe fn pop_up(
    view: *mut AnyObject,
    position: Point<Pixels>,
    items: &[PlatformContextMenuItem],
    marker: MainThreadMarker,
) -> Option<usize> {
    // SAFETY: The caller keeps `view` alive; the target is retained until the menu, which
    // holds it only weakly, has finished tracking.
    unsafe {
        let target: Retained<AnyObject> = msg_send![target_class(), new];
        set_chosen(&target, NO_ID);
        let menu = build_menu(items, &target, marker);

        let view = &*view.cast::<NSView>();
        let height = view.frame().size.height;
        let location = NSPoint::new(
            f32::from(position.x) as f64,
            height - f32::from(position.y) as f64,
        );
        let _: bool = msg_send![
            &menu,
            popUpMenuPositioningItem: Option::<&NSMenuItem>::None,
            atLocation: location,
            inView: view,
        ];

        let chosen = chosen(&target);
        usize::try_from(chosen).ok()
    }
}

fn build_menu(
    items: &[PlatformContextMenuItem],
    target: &AnyObject,
    marker: MainThreadMarker,
) -> Retained<NSMenu> {
    let menu = NSMenu::new(marker);
    // Items are enabled as `disabled` says, not by responder-chain validation.
    menu.setAutoenablesItems(false);
    for item in items {
        menu.addItem(&build_item(item, target, marker));
    }
    menu
}

fn build_item(
    item: &PlatformContextMenuItem,
    target: &AnyObject,
    marker: MainThreadMarker,
) -> Retained<NSMenuItem> {
    // SAFETY: On the main thread (`marker`); `target` outlives the menu, which is only
    // tracked inside `pop_up`, and the selector is implemented by its class.
    unsafe {
        match item {
            PlatformContextMenuItem::Separator => NSMenuItem::separatorItem(marker),
            PlatformContextMenuItem::Item {
                id,
                label,
                keystroke,
                checked,
                disabled,
            } => {
                let key = keystroke
                    .as_ref()
                    .map(|keystroke| key_to_menu_equivalent(keystroke.key()).into_owned())
                    .unwrap_or_default();
                let ns_item = NSMenuItem::initWithTitle_action_keyEquivalent(
                    NSMenuItem::alloc(marker),
                    &NSString::from_str(label),
                    Some(sel!(chooseContextMenuItem:)),
                    &NSString::from_str(&key),
                );
                if let Some(keystroke) = keystroke {
                    let modifiers = keystroke.modifiers();
                    let mut mask = NSEventModifierFlags::empty();
                    for (on, flag) in [
                        (modifiers.platform, NSEventModifierFlags::Command),
                        (modifiers.control, NSEventModifierFlags::Control),
                        (modifiers.alt, NSEventModifierFlags::Option),
                        (modifiers.shift, NSEventModifierFlags::Shift),
                    ] {
                        if on {
                            mask |= flag;
                        }
                    }
                    ns_item.setKeyEquivalentModifierMask(mask);
                }
                let _: () = msg_send![&ns_item, setTarget: target];
                ns_item.setTag(*id as NSInteger);
                ns_item.setEnabled(!disabled);
                if *checked {
                    ns_item.setState(NSControlStateValueOn);
                }
                ns_item
            }
            PlatformContextMenuItem::Submenu {
                label,
                items,
                disabled,
            } => {
                let ns_item = NSMenuItem::new(marker);
                ns_item.setTitle(&NSString::from_str(label));
                ns_item.setTag(NO_ID);
                ns_item.setSubmenu(Some(&build_menu(items, target, marker)));
                ns_item.setEnabled(!disabled);
                ns_item
            }
        }
    }
}

/// The class of the object the items send their action to: it records the chosen
/// item's tag.
fn target_class() -> &'static AnyClass {
    static CLASS: OnceLock<&'static AnyClass> = OnceLock::new();
    CLASS.get_or_init(|| {
        let name = c"GPUIContextMenuTarget";
        let Some(mut decl) = ClassBuilder::new(name, class!(NSObject)) else {
            // Another copy of GPUI in this process has registered the class.
            return AnyClass::get(name).expect("GPUIContextMenuTarget is registered");
        };
        decl.add_ivar::<Cell<NSInteger>>(CHOSEN_IVAR);
        // SAFETY: The function signature matches the selector's Objective-C signature.
        unsafe {
            decl.add_method(
                sel!(chooseContextMenuItem:),
                choose_item as extern "C" fn(_, Sel, *mut AnyObject),
            );
        }
        decl.register()
    })
}

extern "C" fn choose_item(this: &AnyObject, _: Sel, item: *mut AnyObject) {
    if item.is_null() {
        return;
    }
    // SAFETY: AppKit sends this action with the chosen `NSMenuItem`.
    let tag: NSInteger = unsafe { msg_send![item, tag] };
    set_chosen(this, tag);
}

fn chosen_ivar(object: &AnyObject) -> &Cell<NSInteger> {
    let ivar = object
        .class()
        .instance_variable(CHOSEN_IVAR)
        .expect("GPUIContextMenuTarget has a chosen ivar");
    // SAFETY: The ivar was declared as a `Cell<NSInteger>`.
    unsafe { ivar.load::<Cell<NSInteger>>(object) }
}

fn set_chosen(object: &AnyObject, tag: NSInteger) {
    chosen_ivar(object).set(tag);
}

fn chosen(object: &AnyObject) -> NSInteger {
    chosen_ivar(object).get()
}
